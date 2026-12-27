import Buffer_Test_Support
import Cardinal
import Matrix
import Ordinal
import Tensor
import Testing

@Suite
struct `Tensor.Factorization Tests` {}

private typealias Rows<Element> = Tensor.Value<Element, 2, Tensor.Layout.Row>

private func tensor<Element>(_ rows: Int, _ columns: Int, _ elements: [Element]) throws -> Rows<Element> {
    try Tensor.Value(shape: Tensor.Shape([Cardinal(UInt(rows)), Cardinal(UInt(columns))]), elements: elements)
}

private func vector<Element>(_ elements: [Element]) throws -> Tensor.Value<Element, 1, Tensor.Layout.Row> {
    try Tensor.Value(shape: Tensor.Shape([Cardinal(UInt(elements.count))]), elements: elements)
}

private func entry<Element>(_ value: borrowing Rows<Element>, _ row: Int, _ column: Int) throws -> Element {
    try value.element(at: Tensor.Index.Position([Ordinal(UInt(row)), Ordinal(UInt(column))]))
}

private func random<Element: BinaryFloatingPoint>(_ count: Int, _ generator: inout Model.Random) -> [Element] {
    (0..<count).map { _ in Element(Int(generator.next() >> 44)) / 524_288 - 1 }
}

private func largest<Element: BinaryFloatingPoint>(_ value: borrowing Rows<Element>) -> Element {
    value.map(\.magnitude).maximum() ?? 0
}

private func holds<Element: BinaryFloatingPoint>(_: Element.Type, order: Int, width: Int) throws -> Bool {
    var generator = Model.Random(seed: UInt64(order * 1000 + width))
    let matrix: Rows<Element> = try tensor(order, order, random(order * order, &generator))
    let right: Rows<Element> = try tensor(order, width, random(order * width, &generator))
    let solution = try matrix.factorization().solved(right)
    let residual = try matrix.multiplied(by: solution).subtracting(right)
    let size = Element(order) * largest(matrix) * largest(solution) + largest(right)
    return largest(residual) <= Element(order) * .ulpOfOne * size
}

private func refusal<Element: BinaryFloatingPoint>(
    of matrix: borrowing Rows<Element>
) -> Tensor.Factorization<Element>.Error? {
    do throws(Tensor.Factorization<Element>.Error) {
        _ = try matrix.factorization()
        return nil
    } catch {
        return error
    }
}

extension `Tensor.Factorization Tests` {
    @Test
    func `a matrix with a zero in its first pivot solves by exchanging rows`() throws {
        let factorization = try tensor(3, 3, [0.0, 2, 1, 1, 0, 0, 0, 0, 4]).factorization()
        let solution = try factorization.solved(vector([7.0, 5, 12]))

        #expect(factorization.determinant == -8)
        for (index, expected) in [5.0, 2, 3].enumerated() {
            #expect(try solution.element(at: Tensor.Index.Position([Ordinal(UInt(index))])) == expected)
        }
    }

    @Test
    func `a tiny pivot does not spoil the solution`() throws {
        let solution = try tensor(2, 2, [1e-20, 1.0, 1, 1]).factorization().solved(tensor(2, 1, [1.0, 2]))

        #expect(try entry(solution, 0, 0) == 1)
        #expect(try entry(solution, 1, 0) == 1)
    }

    @Test
    func `a transposed matrix is read through its strides`() throws {
        let factorization = try tensor(2, 2, [1.0, 2, 0, 1]).transposed().factorization()
        let solution = try factorization.solved(tensor(1, 2, [3.0, 7]).transposed())

        #expect(try entry(solution, 0, 0) == 3)
        #expect(try entry(solution, 1, 0) == 1)
    }

    @Test
    func `equal matrices have equal factorizations of their order`() throws {
        let factorization = try tensor(2, 2, [2.0, 1, 1, 3]).factorization()

        #expect(try factorization == tensor(2, 2, [2.0, 1, 1, 3]).factorization())
        #expect(try factorization != tensor(2, 2, [2.0, 1, 1, 4]).factorization())
        #expect(factorization.order == 2)
    }

    @Test
    func `a singular matrix is refused`() throws {
        #expect(try refusal(of: tensor(3, 3, [1.0, 2, 3, 4, 5, 6, 7, 8, 9])) == .singular)
        #expect(try refusal(of: tensor(3, 3, [1 as Float, 2, 3, 4, 5, 6, 7, 8, 9])) == .singular)
        #expect(try refusal(of: tensor(2, 2, [1.0, 2, 2, 4])) == .singular)
        #expect(try refusal(of: tensor(2, 2, [1.0, 2, 0, 0])) == .singular)
        #expect(try refusal(of: tensor(2, 2, [1.0, 0, 2, 0])) == .singular)
    }

    @Test
    func `rows and columns of very different sizes are not singular`() throws {
        #expect(try tensor(2, 2, [1.0, 0, 0, 1e-30]).factorization().determinant == 1e-30)
        #expect(try refusal(of: tensor(2, 2, [1.0, 1, 1e-30, 2e-30])) == nil)
    }

    @Test
    func `a pivot as small as the rounding error is singular, and one twice as large is not`() throws {
        let rounding = 16 * Double.ulpOfOne

        #expect(try refusal(of: tensor(2, 2, [1, 1, 1, 1 + rounding])) == .singular)
        #expect(try refusal(of: tensor(2, 2, [1, 1, 1, 1 + 2 * rounding])) == nil)
    }

    @Test
    func `an exchanged row keeps the size it is judged by`() throws {
        #expect(try tensor(2, 2, [0, 1e-30, 1, 1]).factorization().determinant == -1e-30)
    }

    @Test
    func `a matrix that is not square is refused with its extents`() throws {
        #expect(try refusal(of: tensor(1, 2, [1.0, 2])) == .notSquare(rows: 1, columns: 2))
    }

    @Test
    func `a value that is not finite is refused`() throws {
        #expect(try refusal(of: tensor(2, 2, [1.0, .nan, 0, 1])) == .notFinite)
        #expect(try refusal(of: tensor(2, 2, [1.0, 0, .infinity, 1])) == .notFinite)
    }

    @Test
    func `elimination past the largest number is refused`() throws {
        let large = Double.greatestFiniteMagnitude
        #expect(try refusal(of: tensor(2, 2, [large, -large, large, large])) == .notFinite)
    }

    @Test
    func `a right-hand side of another length is refused`() throws {
        let factorization = try tensor(2, 2, [1.0, 0, 0, 1]).factorization()

        #expect(throws: Tensor.Broadcast.Error.incompatibleShapes(axis: 0, lhs: 2, rhs: 3)) {
            _ = try factorization.solved(vector([1.0, 2, 3]))
        }
        #expect(throws: Tensor.Broadcast.Error.incompatibleShapes(axis: 0, lhs: 2, rhs: 1)) {
            _ = try factorization.solved(tensor(1, 2, [1.0, 2]))
        }
    }

    @Test
    func `the empty matrix has determinant one`() throws {
        let factorization = try tensor(0, 0, [Double]()).factorization()

        #expect(factorization.determinant == 1)
        #expect(factorization.inverted().shape.count == 0)
    }

    @Test(arguments: [1, 2, 3, 5, 10, 30, 100])
    func `the matrix times its solution is the right-hand side`(order: Int) throws {
        #expect(try holds(Double.self, order: order, width: 1))
        #expect(try holds(Double.self, order: order, width: 4))
        #expect(try holds(Float.self, order: order, width: 1))
        #expect(try holds(Float.self, order: order, width: 4))
    }

    @Test(arguments: 0..<20)
    func `a 3 by 3 matrix has the determinant and inverse that Matrix gives`(seed: UInt64) throws {
        var generator = Model.Random(seed: seed)
        let elements: [Double] = random(9, &generator)
        let factorization = try tensor(3, 3, elements).factorization()
        let inverse = factorization.inverted()
        let expected = Matrix<3, 3, Double>(
            rows: InlineArray { row in InlineArray { column in elements[row * 3 + column] } }
        )
        let expectedInverse = try expected.inverted()
        let size = largest(inverse)

        #expect((factorization.determinant - expected.determinant).magnitude <= 32 * .ulpOfOne)
        for row in 0..<3 {
            for column in 0..<3 {
                let difference = try entry(inverse, row, column) - expectedInverse.rows[row][column]
                #expect(difference.magnitude <= 32 * .ulpOfOne * size * Swift.max(size, 1))
            }
        }
    }
}
