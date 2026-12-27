import Cardinal
import Difference
import Ordinal
import Tensor
import Testing

enum `Tensor.Shape Tests` {}

extension `Tensor.Shape Tests` {
    @Suite
    struct `Tensor Shape Tests` {
        @Suite struct Unit {}
        @Suite struct `Edge Case` {}
        @Suite struct Integration {}
        @Suite(.serialized) struct Performance {}
    }
}

extension `Tensor.Shape Tests`.`Tensor Shape Tests`.Unit {
    @Test
    func `constructs rank-3 shape with given dims`() throws {
        var dims = InlineArray<3, Cardinal>(repeating: .zero)
        dims[0] = Cardinal(2)
        dims[1] = Cardinal(3)
        dims[2] = Cardinal(4)
        let shape = try Tensor.Shape<3>(dims)
        #expect(shape.dims[0] == Cardinal(2))
        #expect(shape.dims[1] == Cardinal(3))
        #expect(shape.dims[2] == Cardinal(4))
    }

    @Test
    func `constructs rank-1 shape`() throws {
        var dims = InlineArray<1, Cardinal>(repeating: .zero)
        dims[0] = Cardinal(7)
        let shape = try Tensor.Shape<1>(dims)
        #expect(shape.dims[0] == Cardinal(7))
    }
}

private func shape<let Rank: Int>(_ dims: InlineArray<Rank, Cardinal>) throws -> Tensor.Shape<Rank> {
    try Tensor.Shape(dims)
}

private func offset(_ magnitude: Int) -> Difference {
    Difference(exactly: magnitude)
}

extension `Tensor.Shape Tests`.`Tensor Shape Tests`.`Edge Case` {
    @Test
    func `the largest shape holds as many elements as an Int counts`() throws {
        #expect(try shape([49, Cardinal(UInt(Int.max / 49))]).count == Cardinal(UInt(Int.max)))
        #expect(try shape([Cardinal(UInt(Int.max))]).count == Cardinal(UInt(Int.max)))
        #expect(throws: Tensor.Shape<2>.Error.elementCountOverflow) {
            try shape([2, Cardinal(UInt(Int.max / 2 + 1))])
        }
        #expect(throws: Tensor.Shape<1>.Error.elementCountOverflow) { try shape([Cardinal(UInt(Int.max) + 1)]) }
    }

    @Test
    func `an empty axis does not hide extents that are too large`() throws {
        #expect(try shape([0, 5]).count == .zero)
        #expect(try shape([0, Cardinal(UInt(Int.max))]).count == .zero)
        #expect(throws: Tensor.Shape<3>.Error.elementCountOverflow) {
            try shape([0, Cardinal(1 << 32), Cardinal(1 << 32)])
        }
    }

    @Test
    func `a shape without axes holds one element`() throws {
        #expect(try shape([]).count == .one)
    }

    @Test
    func `strides multiply the extents inside each axis`() throws {
        let rows = try Tensor.Strides(rowMajor: shape([2, 3, 4]))
        let columns = try Tensor.Strides(columnMajor: shape([2, 3, 4]))

        #expect((0..<3).map { rows.values[$0] } == [offset(12), offset(4), offset(1)])
        #expect((0..<3).map { columns.values[$0] } == [offset(1), offset(2), offset(6)])
    }

    @Test
    func `the strides of the largest shape are not wrapped`() throws {
        let strides = try Tensor.Strides(rowMajor: shape([2, Cardinal(UInt(Int.max / 2))]))

        #expect(strides.values[0] == offset(Int.max / 2))
    }
}

extension `Tensor.Shape Tests`.`Tensor Shape Tests`.Unit {
    @Test
    func `a linear index counts the positions of a shape in row-major order`() throws {
        let shape = try shape([2, 3, 4])
        for index in 0..<24 {
            let position = try #require(Tensor.Broadcast.position(ofLinearIndex: Ordinal(UInt(index)), in: shape))
            let expected = [index / 12, index / 4 % 3, index % 4].map { Ordinal(UInt($0)) }
            #expect((0..<3).map { position.positions[$0] } == expected)
        }
    }

    @Test
    func `a linear index past the last element has no position`() throws {
        #expect(try Tensor.Broadcast.position(ofLinearIndex: 6, in: shape([2, 3])) == nil)
        #expect(try Tensor.Broadcast.position(ofLinearIndex: 0, in: shape([0, 3])) == nil)
    }

    @Test
    func `an axis of one repeats and every other axis keeps its stride`() throws {
        let strides = try Tensor.Broadcast.strides(of: shape([1, 3, 1]), aligned: shape([2, 3, 1]))

        #expect((0..<3).map { strides.values[$0] } == [offset(0), offset(1), offset(1)])
    }

    @Test
    func `shapes align along the extent that is not one, in either order`() throws {
        let aligned = try Tensor.Broadcast.align(shape([1, 3, 0]), shape([2, 1, 1]))

        #expect((0..<3).map { aligned.dims[$0] } == [2, 3, 0])
    }

    @Test
    func `shapes that differ are refused with the axis and both extents`() throws {
        let (left, right) = try (shape([2, 3]), shape([2, 5]))

        #expect(throws: Tensor.Broadcast.Error.incompatibleShapes(axis: 1, lhs: 3, rhs: 5)) {
            try Tensor.Broadcast.align(left, right)
        }
    }

    @Test
    func `shapes that align to more elements than an Int counts are refused`() throws {
        let (left, right) = try (shape([Cardinal(1 << 32), 1]), shape([1, Cardinal(1 << 32)]))

        #expect(throws: Tensor.Broadcast.Error.elementCountOverflow) { try Tensor.Broadcast.align(left, right) }
    }

    @Test
    func `a position is refused with its first axis outside the shape`() throws {
        let shape = try shape([2, 3])

        #expect(throws: Never.self) { try Tensor.Index.Position<2>([1, 2]).validate(against: shape) }
        #expect(throws: Tensor.Index.Error.outOfBounds(axis: 1, position: 3, bound: 3)) {
            try Tensor.Index.Position<2>([1, 3]).validate(against: shape)
        }
    }
}
