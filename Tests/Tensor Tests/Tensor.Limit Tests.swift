import Cardinal
import Ordinal
import Tensor
import Testing

@Suite
struct `Tensor.Limit Tests` {}

private func tensor<Element, let Rank: Int>(
    _ dims: InlineArray<Rank, Cardinal>,
    _ elements: [Element]
) throws -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
    try Tensor.Value(shape: Tensor.Shape(dims), elements: elements)
}

private func row(_ elements: Int8...) throws -> Tensor.Value<Int8, 2, Tensor.Layout.Row> {
    try tensor([1, Cardinal(UInt(elements.count))], elements)
}

private func column(_ elements: Int8...) throws -> Tensor.Value<Int8, 2, Tensor.Layout.Row> {
    try tensor([Cardinal(UInt(elements.count)), 1], elements)
}

extension `Tensor.Limit Tests` {
    @Test
    func `an empty product with too many elements to store is refused`() throws {
        let rows = try tensor([Cardinal(1 << 32), 0], [Double]())
        let columns = try tensor([0, Cardinal(1 << 32)], [Double]())
        #expect(throws: Tensor.Broadcast.Error.elementCountOverflow) { _ = try rows.multiplied(by: columns) }

        let vector = try tensor([0], [Double]())
        let tall = try tensor([Cardinal(1 << 60), 0], [Double]())
        #expect(throws: Tensor.Broadcast.Error.elementCountOverflow) { _ = try tall.multiplied(by: vector) }

        let left = try tensor([1, Cardinal(1 << 30), 0], [Double]())
        let right = try tensor([1, 0, Cardinal(1 << 30)], [Double]())
        #expect(throws: Tensor.Broadcast.Error.elementCountOverflow) { _ = try left.multiplied(batchedBy: right) }
    }

    @Test
    func `a product over no terms is zero`() throws {
        let product = try tensor([2, 0], [Int]()).multiplied(by: tensor([0, 3], [Int]()))

        #expect(product.shape.count == 6)
        #expect(product.map { $0 == 0 ? 1 : 0 }.sum() == 6)
    }

    @Test(.timeLimit(.minutes(1)))
    func `an empty tensor with a very long axis is done at once`() throws {
        let long = Cardinal(UInt(Int.max))

        #expect(try tensor([0, long], [Int]()).transposed().shape.dims[0] == long)
        #expect(try tensor([0, long], [Int]()).map { $0 }.sum() == 0)
        #expect(try tensor([long, 0, 1], [Int]()).multiplied(batchedBy: tensor([long, 1, 0], [Int]())).sum() == 0)
    }

    @Test
    func `a tensor without axes holds one element`() throws {
        let scalar: Tensor.Value<Int, 0, Tensor.Layout.Row> = try tensor([], [7])

        #expect(try scalar.adding(scalar).element(at: Tensor.Index.Position([])) == 14)
    }

    @Test
    func `the largest results of integer elements are kept`() throws {
        #expect(try row(100, -100).adding(row(27, -28)).maximum() == .max)
        #expect(try row(100, -100).adding(row(27, -28)).minimum() == .min)
        #expect(try row(100, -100).subtracting(row(-27, 28)).maximum() == .max)
        #expect(try row(64, 1).multiplying(elementWise: row(-2, 1)).minimum() == .min)
        #expect(try row(-64, 1).scaled(by: 2).minimum() == .min)
        #expect(try row(100, 27).sum() == .max)
        #expect(try row(64, -2).product() == .min)
        #expect(try row(10, 1).multiplied(by: column(12, 7)).sum() == .max)
    }

    @Test(.timeLimit(.minutes(1)))
    func `a sum of elements stops one past the largest integer`() async {
        await #expect(processExitsWith: .failure) { _ = try row(100).adding(row(28)) }
        await #expect(processExitsWith: .failure) { _ = try row(-100).subtracting(row(29)) }
        await #expect(processExitsWith: .failure) { _ = try row(100, 28).sum() }
    }

    @Test(.timeLimit(.minutes(1)))
    func `a product of elements stops one past the largest integer`() async {
        await #expect(processExitsWith: .failure) { _ = try row(64).multiplying(elementWise: row(2)) }
        await #expect(processExitsWith: .failure) { _ = try row(64).scaled(by: 2) }
        await #expect(processExitsWith: .failure) { _ = try row(64, 2).product() }
    }

    @Test(.timeLimit(.minutes(1)))
    func `a matrix product stops where a term or its sum does not fit`() async {
        await #expect(processExitsWith: .failure) { _ = try row(64).multiplied(by: column(2)) }
        await #expect(processExitsWith: .failure) { _ = try row(10, 1).multiplied(by: column(12, 8)) }
    }

    @Test
    func `every operation holds exactly the elements of its shape`() throws {
        let left = try tensor([2, 1, 3], [1, 2, 3, 4, 5, 6])
        let right = try tensor([1, 2, 3], [10, 20, 30, 40, 50, 60])

        #expect(try left.adding(right).sum() == 462)
        #expect(try left.adding(right).shape.count == 12)
        #expect(left.map { $0 }.sum() == 21)
        #expect(try left.reshape(to: Tensor.Shape([6])).sum() == 21)
        #expect(try tensor([2, 3], [1, 2, 3, 4, 5, 6]).transposed().map { $0 }.sum() == 21)
        #expect(try left.multiplied(batchedBy: tensor([2, 3, 1], [1, 1, 1, 1, 1, 1])).sum() == 21)
    }
}
