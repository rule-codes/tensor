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
        let triangles: Triangles

        @usableFromInline
        let rows: [Int]

        @usableFromInline
        let sign: FloatingPointSign

        @inlinable
        init(triangles: Triangles, rows: [Int], sign: FloatingPointSign) {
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
        let shape = matrix._shape
        guard shape.dims[0] == shape.dims[1] else {
            throw .notSquare(rows: shape.dims[0], columns: shape.dims[1])
        }
        var elements = [Element]()
        elements.reserveCapacity(Int(bitPattern: shape.count))
        for offset in Tensor.Shape.Walk(shape, strides: matrix._strides) {
            elements.append(matrix.element(offset: offset))
        }
        guard elements.allSatisfy(\.isFinite) else { throw .notFinite }
        var triangles = Triangles(elements: consume elements, order: Int(bitPattern: shape.dims[0]))
        guard var scale = Scale(triangles) else { throw .singular }

        let order = triangles.order
        let rounding = Element(Swift.max(order, 16)) * .ulpOfOne
        var rows = Array(triangles.indices)
        var sign = FloatingPointSign.plus
        for column in triangles.indices {
            var pivot = column
            var largest = scale.size(of: triangles[column, column], row: column, column: column, order: order)
            for row in triangles.indices(after: column) {
                let size = scale.size(of: triangles[row, column], row: row, column: column, order: order)
                if size > largest {
                    pivot = row
                    largest = size
                }
            }
            guard largest.isFinite else { throw .notFinite }
            guard largest > rounding else { throw .singular }
            if pivot != column {
                triangles.exchange(column, pivot)
                rows.swapAt(column, pivot)
                scale.exponents.swapAt(column, pivot)
                sign = sign == .plus ? .minus : .plus
            }
            for row in triangles.indices(after: column) { triangles.eliminate(column, from: row) }
        }
        self.init(triangles: triangles, rows: rows, sign: sign)
    }
}

extension Tensor.Factorization {

    @inlinable
    public var order: Cardinal { Cardinal(UInt(rows.count)) }

    @inlinable
    public var determinant: Element {
        var product: Element = sign == .plus ? 1 : -1
        for index in triangles.indices { product *= triangles[index, index] }
        return product
    }

    @inlinable
    public func inverted() -> Tensor.Value<Element, 2, Tensor.Layout.Row> {
        solution(shape: Tensor.Shape(self), columns: triangles.indices) { row, column in row == column ? 1 : 0 }
    }

    @inlinable
    public func solved<Layout: Tensor.Layout.`Protocol`>(
        _ right: borrowing Tensor.Value<Element, 1, Layout>
    ) throws(Tensor.Broadcast.Error) -> Tensor.Value<Element, 1, Tensor.Layout.Row> {
        let shape = right._shape
        guard shape.dims[0] == order else {
            throw .incompatibleShapes(axis: .zero, lhs: order, rhs: shape.dims[0])
        }
        let steps = right._strides.steps
        return solution(shape: shape, columns: 0..<1) { row, _ in right.element(offset: row &* steps[0]) }
    }

    @inlinable
    public func solved<Layout: Tensor.Layout.`Protocol`>(
        _ right: borrowing Tensor.Value<Element, 2, Layout>
    ) throws(Tensor.Broadcast.Error) -> Tensor.Value<Element, 2, Tensor.Layout.Row> {
        let shape = right._shape
        guard shape.dims[0] == order else {
            throw .incompatibleShapes(axis: .zero, lhs: order, rhs: shape.dims[0])
        }
        let steps = right._strides.steps
        return solution(shape: shape, columns: shape.range(along: 1)) { row, column in
            right.element(offset: row &* steps[0] &+ column &* steps[1])
        }
    }

    @inlinable
    @inline(__always)
    func solution<let Rank: Int>(
        shape: Tensor.Shape<Rank>,
        columns: Range<Int>,
        right: (_ row: Int, _ column: Int) -> Element
    ) -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
        var solution = Tensor.Value<Element, Rank, Tensor.Layout.Row>.storage(for: shape)
        for row in rows {
            for column in columns { Tensor.Value<Element, Rank, Tensor.Layout.Row>.append(right(row, column), to: &solution) }
        }
        for row in triangles.indices {
            for column in 0..<row {
                Self.subtract(column, from: row, times: triangles[row, column], columns: columns, in: &solution)
            }
        }
        for row in triangles.indices.reversed() {
            for column in triangles.indices(after: row) {
                Self.subtract(column, from: row, times: triangles[row, column], columns: columns, in: &solution)
            }
            let pivot = triangles[row, row]
            for index in columns { solution[Self.index(row &* columns.upperBound &+ index)] /= pivot }
        }
        return Tensor.Value(rowMajor: shape, storage: solution)
    }

    @inlinable
    @inline(__always)
    static func subtract(
        _ source: Int,
        from target: Int,
        times factor: Element,
        columns: Range<Int>,
        in solution: inout Buffer<Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>>.Linear
    ) {
        for index in columns {
            solution[Self.index(target &* columns.upperBound &+ index)] -=
                factor * solution[Self.index(source &* columns.upperBound &+ index)]
        }
    }

    @inlinable
    static func index(_ offset: Int) -> Index<Element> {
        Index<Element>(_unchecked: Ordinal(UInt(bitPattern: offset)))
    }
}
