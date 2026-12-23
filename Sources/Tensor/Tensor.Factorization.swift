public import Buffer
public import Buffer_Linear
public import Cardinal
public import Index
public import Memory
public import Ordinal
public import Storage
public import Tagged

extension Tensor {

    public struct Factorization<Element: Copyable & BinaryFloatingPoint> {

        @usableFromInline
        let triangles: [Element]

        @usableFromInline
        let rows: [Int]

        @usableFromInline
        let sign: FloatingPointSign

        @inlinable
        init(triangles: [Element], rows: [Int], sign: FloatingPointSign) {
            self.triangles = triangles
            self.rows = rows
            self.sign = sign
        }
    }
}

extension Tensor.Factorization: Swift.Sendable where Element: Swift.Sendable {}

extension Tensor.Factorization: Swift.Equatable {}

extension Tensor.Factorization: Swift.Hashable {}

extension Tensor.Factorization {

    @inlinable
    init<Layout: Tensor.Layout.`Protocol`>(
        _ matrix: borrowing Tensor.Value<Element, 2, Layout>
    ) throws(Error) {
        let shape = matrix.shape
        guard shape.dims[0] == shape.dims[1] else {
            throw .notSquare(rows: shape.dims[0], columns: shape.dims[1])
        }
        let order = Int(bitPattern: shape.dims[0])
        var entries = [Element]()
        entries.reserveCapacity(order * order)
        for row in 0..<order {
            for column in 0..<order { entries.append(matrix.entry(row, column)) }
        }
        guard entries.allSatisfy(\.isFinite) else { throw .notFinite }
        guard var scale = Scale(entries, order: order) else { throw .singular }

        let rounding = Element(Swift.max(order, 16)) * .ulpOfOne
        var rows = Array(0..<order)
        var sign = FloatingPointSign.plus
        for column in 0..<order {
            var pivot = column
            var largest = scale.size(of: entries[column * order + column], row: column, column: column)
            for row in (column + 1)..<order {
                let size = scale.size(of: entries[row * order + column], row: row, column: column)
                if size > largest {
                    pivot = row
                    largest = size
                }
            }
            guard largest.isFinite else { throw .notFinite }
            guard largest > rounding else { throw .singular }
            if pivot != column {
                for index in 0..<order {
                    entries.swapAt(column * order + index, pivot * order + index)
                }
                rows.swapAt(column, pivot)
                scale.exponents.swapAt(column, pivot)
                sign = sign == .plus ? .minus : .plus
            }
            for row in (column + 1)..<order {
                let factor = entries[row * order + column] / entries[column * order + column]
                entries[row * order + column] = factor
                for index in (column + 1)..<order {
                    entries[row * order + index] -= factor * entries[column * order + index]
                }
            }
        }
        self.init(triangles: entries, rows: rows, sign: sign)
    }
}

extension Tensor.Factorization {

    @inlinable
    public var order: Cardinal { Cardinal(UInt(rows.count)) }

    @inlinable
    public var determinant: Element {
        var product: Element = sign == .plus ? 1 : -1
        for index in rows.indices { product *= triangles[index * rows.count + index] }
        return product
    }

    @inlinable
    public func inverted() -> Tensor.Value<Element, 2, Tensor.Layout.Row> {
        solution(shape: Tensor.Shape([order, order]), width: rows.count) { row, column in row == column ? 1 : 0 }
    }

    @inlinable
    public func solved<Layout: Tensor.Layout.`Protocol`>(
        _ right: borrowing Tensor.Value<Element, 1, Layout>
    ) throws(Tensor.Broadcast.Error) -> Tensor.Value<Element, 1, Tensor.Layout.Row> {
        let shape = right.shape
        guard shape.dims[0] == order else {
            throw .incompatibleShapes(axis: .zero, lhs: order, rhs: shape.dims[0])
        }
        return solution(shape: shape, width: 1) { row, _ in right.entry(row) }
    }

    @inlinable
    public func solved<Layout: Tensor.Layout.`Protocol`>(
        _ right: borrowing Tensor.Value<Element, 2, Layout>
    ) throws(Tensor.Broadcast.Error) -> Tensor.Value<Element, 2, Tensor.Layout.Row> {
        let shape = right.shape
        guard shape.dims[0] == order else {
            throw .incompatibleShapes(axis: .zero, lhs: order, rhs: shape.dims[0])
        }
        return solution(shape: shape, width: Int(bitPattern: shape.dims[1])) { row, column in right.entry(row, column) }
    }

    @inlinable
    func solution<let Rank: Int>(
        shape: Tensor.Shape<Rank>,
        width: Int,
        right: (_ row: Int, _ column: Int) -> Element
    ) -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
        let order = rows.count
        var solution = Buffer<
            Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>
        >.Linear(
            minimumCapacity: Tagged<Element, Cardinal>(_unchecked: shape.count)
        )
        for row in rows {
            for column in 0..<width { solution.append(right(row, column)) }
        }
        for row in 0..<order {
            for column in 0..<row {
                Self.subtract(column, from: row, times: triangles[row * order + column], width: width, in: &solution)
            }
        }
        for row in (0..<order).reversed() {
            for column in (row + 1)..<order {
                Self.subtract(column, from: row, times: triangles[row * order + column], width: width, in: &solution)
            }
            let pivot = triangles[row * order + row]
            for index in 0..<width { solution[Self.index(row * width + index)] /= pivot }
        }
        return Tensor.Value(shape: shape, strides: Tensor.Strides(rowMajor: shape), storage: solution)
    }

    @inlinable
    static func subtract(
        _ source: Int,
        from target: Int,
        times factor: Element,
        width: Int,
        in solution: inout Buffer<Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>>.Linear
    ) {
        for index in 0..<width {
            solution[Self.index(target * width + index)] -= factor * solution[Self.index(source * width + index)]
        }
    }

    @inlinable
    static func index(_ offset: Int) -> Index<Element> {
        Index<Element>(_unchecked: Ordinal(UInt(offset)))
    }
}
