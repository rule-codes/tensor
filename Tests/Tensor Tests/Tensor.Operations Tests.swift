import Cardinal
import Difference
import Ordinal
import Tensor
import Testing

enum `Tensor.Operations Tests` {}

extension `Tensor.Operations Tests` {
    @Suite
    struct `Tensor Value Operations Tests` {
        @Suite struct Unit {}
        @Suite struct `Edge Case` {}
        @Suite struct Integration {}
        @Suite(.serialized) struct Performance {}
    }
}

private func readElement<Element: Copyable, Layout: Tensor.Layout.`Protocol`>(
    from tensor: borrowing Tensor.Value<Element, 2, Layout>,
    at i: Int,
    _ j: Int
) throws(Tensor.Index.Error) -> Element where Element: Copyable {
    var positions = InlineArray<2, Ordinal>(repeating: Ordinal(0))
    positions[0] = Ordinal(UInt(i))
    positions[1] = Ordinal(UInt(j))
    let pos = Tensor.Index.Position<2>(positions)
    return try tensor.element(at: pos)
}

private func rank2Shape(_ rows: Int, _ cols: Int) throws(Tensor.Shape<2>.Error) -> Tensor.Shape<2> {
    var dims = InlineArray<2, Cardinal>(repeating: .zero)
    dims[0] = Cardinal(UInt(rows))
    dims[1] = Cardinal(UInt(cols))
    return try Tensor.Shape<2>(dims)
}

private func readElement3<Element: Copyable, Layout: Tensor.Layout.`Protocol`>(
    from tensor: borrowing Tensor.Value<Element, 3, Layout>,
    at i: Int,
    _ j: Int,
    _ k: Int
) throws(Tensor.Index.Error) -> Element where Element: Copyable {
    var positions = InlineArray<3, Ordinal>(repeating: Ordinal(0))
    positions[0] = Ordinal(UInt(i))
    positions[1] = Ordinal(UInt(j))
    positions[2] = Ordinal(UInt(k))
    let pos = Tensor.Index.Position<3>(positions)
    return try tensor.element(at: pos)
}

private func rank3Shape(_ d0: Int, _ d1: Int, _ d2: Int) throws(Tensor.Shape<3>.Error) -> Tensor.Shape<3> {
    var dims = InlineArray<3, Cardinal>(repeating: .zero)
    dims[0] = Cardinal(UInt(d0))
    dims[1] = Cardinal(UInt(d1))
    dims[2] = Cardinal(UInt(d2))
    return try Tensor.Shape<3>(dims)
}

extension `Tensor.Operations Tests`.`Tensor Value Operations Tests`.Unit {
    @Test
    func `element-wise addition produces correct sums`() throws {
        let shape = try rank2Shape(2, 2)
        let a = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: shape,
            elements: [1, 2, 3, 4]
        )
        let b = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: shape,
            elements: [10, 20, 30, 40]
        )
        let result = try a.adding(b)
        #expect(try readElement(from: result, at: 0, 0) == 11)
        #expect(try readElement(from: result, at: 0, 1) == 22)
        #expect(try readElement(from: result, at: 1, 0) == 33)
        #expect(try readElement(from: result, at: 1, 1) == 44)
    }

    @Test
    func `element-wise subtraction produces correct differences`() throws {
        let shape = try rank2Shape(2, 2)
        let a = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: shape,
            elements: [10, 20, 30, 40]
        )
        let b = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: shape,
            elements: [1, 2, 3, 4]
        )
        let result = try a.subtracting(b)
        #expect(try readElement(from: result, at: 0, 0) == 9)
        #expect(try readElement(from: result, at: 1, 1) == 36)
    }

    @Test
    func `scalar multiplication scales every element by the scalar`() throws {
        let shape = try rank2Shape(2, 2)
        let a = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: shape,
            elements: [1, 2, 3, 4]
        )
        let result = a.scaled(by: 3)
        #expect(try readElement(from: result, at: 0, 0) == 3)
        #expect(try readElement(from: result, at: 1, 1) == 12)
    }

    @Test
    func `sum reduction returns total across all elements`() throws {
        let shape = try rank2Shape(2, 3)
        let a = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: shape,
            elements: [1, 2, 3, 4, 5, 6]
        )
        #expect(a.sum() == 21)
    }

    @Test
    func `product reduction returns multiplied total`() throws {
        let shape = try rank2Shape(2, 2)
        let a = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: shape,
            elements: [1, 2, 3, 4]
        )
        #expect(a.product() == 24)
    }

    @Test
    func `min and max reductions return extremes`() throws {
        let shape = try rank2Shape(2, 2)
        let a = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: shape,
            elements: [4, 1, 9, 3]
        )
        #expect(a.minimum() == 1)
        #expect(a.maximum() == 9)
    }

    @Test
    func `transpose swaps axes for rank-2 tensor`() throws {
        let shape = try rank2Shape(2, 3)
        let a = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: shape,
            elements: [1, 2, 3, 4, 5, 6]
        )

        let tA = a.transposed()
        #expect(tA.shape.dims[0] == Cardinal(3))
        #expect(tA.shape.dims[1] == Cardinal(2))
        #expect(try readElement(from: tA, at: 0, 0) == 1)
        #expect(try readElement(from: tA, at: 0, 1) == 4)
        #expect(try readElement(from: tA, at: 2, 1) == 6)
    }

    @Test
    func `matmul of 2x3 by 3x2 produces 2x2 result`() throws {
        let aShape = try rank2Shape(2, 3)
        let bShape = try rank2Shape(3, 2)
        let a = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: aShape,
            elements: [1, 2, 3, 4, 5, 6]
        )
        let b = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: bShape,
            elements: [7, 8, 9, 10, 11, 12]
        )

        let c = try a.multiplied(by: b)
        #expect(c.shape.dims[0] == Cardinal(2))
        #expect(c.shape.dims[1] == Cardinal(2))
        #expect(try readElement(from: c, at: 0, 0) == 58)
        #expect(try readElement(from: c, at: 0, 1) == 64)
        #expect(try readElement(from: c, at: 1, 0) == 139)
        #expect(try readElement(from: c, at: 1, 1) == 154)
    }

    @Test
    func `reshape from rank-1 to rank-2 preserves elements`() throws {

        var dims1 = InlineArray<1, Cardinal>(repeating: .zero)
        dims1[0] = Cardinal(6)
        let shape1 = try Tensor.Shape<1>(dims1)
        let a = try Tensor.Value<Int, 1, Tensor.Layout.Row>(
            shape: shape1,
            elements: [1, 2, 3, 4, 5, 6]
        )
        let b = try a.reshape(to: try rank2Shape(2, 3))
        #expect(b.shape.dims[0] == Cardinal(2))
        #expect(b.shape.dims[1] == Cardinal(3))
        #expect(try readElement(from: b, at: 0, 0) == 1)
        #expect(try readElement(from: b, at: 1, 2) == 6)

        let c = try b.reshape(to: try rank2Shape(3, 2))
        #expect(c.shape.dims[0] == Cardinal(3))
        #expect(c.shape.dims[1] == Cardinal(2))
        #expect(try readElement(from: c, at: 0, 0) == 1)
        #expect(try readElement(from: c, at: 2, 1) == 6)
    }

    @Test
    func `map applies transform to every element`() throws {
        let shape = try rank2Shape(2, 2)
        let a = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: shape,
            elements: [1, 2, 3, 4]
        )
        let doubled: Tensor.Value<Int, 2, Tensor.Layout.Row> =
            a.map { (x: Int) -> Int in x * 2 }
        #expect(try readElement(from: doubled, at: 0, 0) == 2)
        #expect(try readElement(from: doubled, at: 1, 1) == 8)
    }

    @Test
    func `broadcast addition of (1,3) and (2,3) repeats the length-1 row`() throws {
        var dimsA = InlineArray<2, Cardinal>(repeating: .zero)
        dimsA[0] = .one
        dimsA[1] = Cardinal(3)
        let a = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: try Tensor.Shape<2>(dimsA),
            elements: [1, 2, 3]
        )
        let b = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: try rank2Shape(2, 3),
            elements: [10, 20, 30, 40, 50, 60]
        )
        let result = try a.adding(b)
        #expect(result.shape.dims[0] == Cardinal(2))
        #expect(result.shape.dims[1] == Cardinal(3))
        #expect(try readElement(from: result, at: 0, 0) == 11)
        #expect(try readElement(from: result, at: 0, 1) == 22)
        #expect(try readElement(from: result, at: 0, 2) == 33)
        #expect(try readElement(from: result, at: 1, 0) == 41)
        #expect(try readElement(from: result, at: 1, 1) == 52)
        #expect(try readElement(from: result, at: 1, 2) == 63)
    }

    @Test
    func `broadcast addition of (2,1) and (1,2) produces the outer sum`() throws {
        var dimsA = InlineArray<2, Cardinal>(repeating: .zero)
        dimsA[0] = Cardinal(2)
        dimsA[1] = .one
        let a = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: try Tensor.Shape<2>(dimsA),
            elements: [1, 2]
        )
        var dimsB = InlineArray<2, Cardinal>(repeating: .zero)
        dimsB[0] = .one
        dimsB[1] = Cardinal(2)
        let b = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: try Tensor.Shape<2>(dimsB),
            elements: [10, 20]
        )
        let result = try a.adding(b)
        #expect(result.shape.dims[0] == Cardinal(2))
        #expect(result.shape.dims[1] == Cardinal(2))
        #expect(try readElement(from: result, at: 0, 0) == 11)
        #expect(try readElement(from: result, at: 0, 1) == 21)
        #expect(try readElement(from: result, at: 1, 0) == 12)
        #expect(try readElement(from: result, at: 1, 1) == 22)
    }

    @Test
    func `broadcast addition of rank-3 (2,1,3) and (1,2,3) broadcasts two distinct axes`() throws {
        let a = try Tensor.Value<Int, 3, Tensor.Layout.Row>(
            shape: try rank3Shape(2, 1, 3),
            elements: [1, 2, 3, 4, 5, 6]
        )
        let b = try Tensor.Value<Int, 3, Tensor.Layout.Row>(
            shape: try rank3Shape(1, 2, 3),
            elements: [10, 20, 30, 40, 50, 60]
        )
        let result = try a.adding(b)
        #expect(result.shape.dims[0] == Cardinal(2))
        #expect(result.shape.dims[1] == Cardinal(2))
        #expect(result.shape.dims[2] == Cardinal(3))
        #expect(try readElement3(from: result, at: 0, 0, 0) == 11)
        #expect(try readElement3(from: result, at: 0, 0, 2) == 33)
        #expect(try readElement3(from: result, at: 0, 1, 0) == 41)
        #expect(try readElement3(from: result, at: 0, 1, 2) == 63)
        #expect(try readElement3(from: result, at: 1, 0, 0) == 14)
        #expect(try readElement3(from: result, at: 1, 0, 2) == 36)
        #expect(try readElement3(from: result, at: 1, 1, 0) == 44)
        #expect(try readElement3(from: result, at: 1, 1, 2) == 66)
    }

    @Test
    func `broadcast subtraction of (2,1) and (1,2) produces the outer difference`() throws {
        var dimsA = InlineArray<2, Cardinal>(repeating: .zero)
        dimsA[0] = Cardinal(2)
        dimsA[1] = .one
        let a = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: try Tensor.Shape<2>(dimsA),
            elements: [10, 20]
        )
        var dimsB = InlineArray<2, Cardinal>(repeating: .zero)
        dimsB[0] = .one
        dimsB[1] = Cardinal(2)
        let b = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: try Tensor.Shape<2>(dimsB),
            elements: [1, 2]
        )
        let result = try a.subtracting(b)
        #expect(try readElement(from: result, at: 0, 0) == 9)
        #expect(try readElement(from: result, at: 0, 1) == 8)
        #expect(try readElement(from: result, at: 1, 0) == 19)
        #expect(try readElement(from: result, at: 1, 1) == 18)
    }

    @Test
    func `broadcast element-wise multiplication of (2,1) and (1,2) produces the outer product`()
        throws
    {
        var dimsA = InlineArray<2, Cardinal>(repeating: .zero)
        dimsA[0] = Cardinal(2)
        dimsA[1] = .one
        let a = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: try Tensor.Shape<2>(dimsA),
            elements: [2, 3]
        )
        var dimsB = InlineArray<2, Cardinal>(repeating: .zero)
        dimsB[0] = .one
        dimsB[1] = Cardinal(2)
        let b = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: try Tensor.Shape<2>(dimsB),
            elements: [5, 7]
        )
        let result = try a.multiplying(elementWise: b)
        #expect(try readElement(from: result, at: 0, 0) == 10)
        #expect(try readElement(from: result, at: 0, 1) == 14)
        #expect(try readElement(from: result, at: 1, 0) == 15)
        #expect(try readElement(from: result, at: 1, 1) == 21)
    }
}

extension `Tensor.Operations Tests`.`Tensor Value Operations Tests`.Integration {
    @Test
    func `broadcast align on same shape returns same shape`() throws {
        let s = try rank2Shape(2, 3)
        let aligned = try Tensor.Broadcast.align(s, s)
        #expect(aligned.dims[0] == Cardinal(2))
        #expect(aligned.dims[1] == Cardinal(3))
    }

    @Test
    func `broadcast align with unit axis expands to other operand`() throws {
        var dimsA = InlineArray<2, Cardinal>(repeating: .zero)
        dimsA[0] = .one
        dimsA[1] = Cardinal(3)
        var dimsB = InlineArray<2, Cardinal>(repeating: .zero)
        dimsB[0] = Cardinal(2)
        dimsB[1] = Cardinal(3)
        let a = try Tensor.Shape<2>(dimsA)
        let b = try Tensor.Shape<2>(dimsB)
        let aligned = try Tensor.Broadcast.align(a, b)
        #expect(aligned.dims[0] == Cardinal(2))
        #expect(aligned.dims[1] == Cardinal(3))
    }
}

extension `Tensor.Operations Tests`.`Tensor Value Operations Tests`.`Edge Case` {
    @Test
    func `matmul with incompatible inner dim throws incompatibleShapes`() throws {
        let aShape = try rank2Shape(2, 3)
        let bShape = try rank2Shape(4, 2)
        let a = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: aShape,
            elements: [1, 2, 3, 4, 5, 6]
        )
        let b = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: bShape,
            elements: [1, 2, 3, 4, 5, 6, 7, 8]
        )

        do throws(Tensor.Broadcast.Error) {
            _ = try a.multiplied(by: b)
            #expect(Bool(false), "Expected throw")
        } catch let error {
            switch error {
            case .incompatibleShapes:
                break

            default:
                #expect(Bool(false), "Wrong error variant")
            }
        }
    }

    @Test
    func `reshape with mismatched product throws productNotPreserved`() throws {
        let shape = try rank2Shape(2, 3)
        let a = try Tensor.Value<Int, 2, Tensor.Layout.Row>(
            shape: shape,
            elements: [1, 2, 3, 4, 5, 6]
        )
        let wrong = try rank2Shape(2, 4)
        do throws(Tensor.Reshape.Error) {
            _ = try a.reshape(to: wrong)
            #expect(Bool(false), "Expected throw")
        } catch let error {
            #expect(error == .productNotPreserved(from: Cardinal(6), to: Cardinal(8)))
        }
    }

    @Test
    func `broadcast align on incompatible non-unit dims throws incompatibleShapes`() throws(Tensor.Shape<2>.Error) {
        var dimsA = InlineArray<2, Cardinal>(repeating: .zero)
        dimsA[0] = Cardinal(2)
        dimsA[1] = Cardinal(3)
        var dimsB = InlineArray<2, Cardinal>(repeating: .zero)
        dimsB[0] = Cardinal(2)
        dimsB[1] = Cardinal(5)
        let a = try Tensor.Shape<2>(dimsA)
        let b = try Tensor.Shape<2>(dimsB)

        do throws(Tensor.Broadcast.Error) {
            _ = try Tensor.Broadcast.align(a, b)
            #expect(Bool(false), "Expected throw")
        } catch let error {
            switch error {
            case .incompatibleShapes:
                break

            default:
                #expect(Bool(false), "Wrong error variant")
            }
        }
    }
}

extension `Tensor.Operations Tests` {
    @Suite
    struct `Tensor Numeric Operations Tests` {
        @Suite struct Unit {}
        @Suite struct `Edge Case` {}
        @Suite struct Integration {}
        @Suite(.serialized) struct Performance {}
    }
}

private func rank1Tensor(
    _ elements: [Double]
) -> Tensor.Value<Double, 1, Tensor.Layout.Row> {
    var dims = InlineArray<1, Cardinal>(repeating: .zero)
    dims[0] = Cardinal(UInt(elements.count))
    let result: Tensor.Value<Double, 1, Tensor.Layout.Row>
    do throws(Tensor.Shape<1>.Error) {
        result = try Tensor.Value<Double, 1, Tensor.Layout.Row>(
            shape: Tensor.Shape<1>(dims),
            elements: elements
        )
    } catch {
        preconditionFailure("rank1Tensor: element count by construction")
    }
    return result
}

private func rank2Tensor(
    _ rows: Int,
    _ cols: Int,
    _ elements: [Double]
) -> Tensor.Value<Double, 2, Tensor.Layout.Row> {
    var dims = InlineArray<2, Cardinal>(repeating: .zero)
    dims[0] = Cardinal(UInt(rows))
    dims[1] = Cardinal(UInt(cols))
    let result: Tensor.Value<Double, 2, Tensor.Layout.Row>
    do throws(Tensor.Shape<2>.Error) {
        result = try Tensor.Value<Double, 2, Tensor.Layout.Row>(
            shape: Tensor.Shape<2>(dims),
            elements: elements
        )
    } catch {
        preconditionFailure("rank2Tensor: element count by construction")
    }
    return result
}

private func rank3Tensor(
    _ batches: Int,
    _ rows: Int,
    _ cols: Int,
    _ elements: [Double]
) -> Tensor.Value<Double, 3, Tensor.Layout.Row> {
    var dims = InlineArray<3, Cardinal>(repeating: .zero)
    dims[0] = Cardinal(UInt(batches))
    dims[1] = Cardinal(UInt(rows))
    dims[2] = Cardinal(UInt(cols))
    let result: Tensor.Value<Double, 3, Tensor.Layout.Row>
    do throws(Tensor.Shape<3>.Error) {
        result = try Tensor.Value<Double, 3, Tensor.Layout.Row>(
            shape: Tensor.Shape<3>(dims),
            elements: elements
        )
    } catch {
        preconditionFailure("rank3Tensor: element count by construction")
    }
    return result
}

private func readElement<Element: Copyable, Layout: Tensor.Layout.`Protocol`>(
    from tensor: borrowing Tensor.Value<Element, 1, Layout>,
    at i: Int
) throws(Tensor.Index.Error) -> Element {
    var positions = InlineArray<1, Ordinal>(repeating: Ordinal(0))
    positions[0] = Ordinal(UInt(i))
    let position = Tensor.Index.Position<1>(positions)
    return try tensor.element(at: position)
}

private func readElement<Element: Copyable, Layout: Tensor.Layout.`Protocol`>(
    from tensor: borrowing Tensor.Value<Element, 3, Layout>,
    at b: Int,
    _ i: Int,
    _ j: Int
) throws(Tensor.Index.Error) -> Element {
    var positions = InlineArray<3, Ordinal>(repeating: Ordinal(0))
    positions[0] = Ordinal(UInt(b))
    positions[1] = Ordinal(UInt(i))
    positions[2] = Ordinal(UInt(j))
    let position = Tensor.Index.Position<3>(positions)
    return try tensor.element(at: position)
}

private let elementWiseTolerance: Double = 1e-12

extension `Tensor.Operations Tests`.`Tensor Numeric Operations Tests`.Unit {
    @Test
    func `exp at zero equals one for every element`() throws(Tensor.Index.Error) {
        let zeros = rank1Tensor([0.0, 0.0, 0.0])
        let result = zeros.exp()
        #expect(try readElement(from: result, at: 0) == 1.0)
        #expect(try readElement(from: result, at: 1) == 1.0)
        #expect(try readElement(from: result, at: 2) == 1.0)
    }

    @Test
    func `log of e equals one`() throws(Tensor.Index.Error) {
        let e = 2.718281828459045
        let input = rank1Tensor([e])
        let result = input.log()
        let value = try readElement(from: result, at: 0)
        #expect((value - 1.0).magnitude < elementWiseTolerance)
    }

    @Test
    func `sqrt of four equals two`() throws(Tensor.Index.Error) {
        let input = rank1Tensor([4.0, 9.0, 16.0])
        let result = input.sqrt()
        #expect(try readElement(from: result, at: 0) == 2.0)
        #expect(try readElement(from: result, at: 1) == 3.0)
        #expect(try readElement(from: result, at: 2) == 4.0)
    }

    @Test
    func `sin at zero equals zero`() throws(Tensor.Index.Error) {
        let input = rank1Tensor([0.0])
        let result = input.sin()
        #expect(try readElement(from: result, at: 0) == 0.0)
    }

    @Test
    func `cos at zero equals one`() throws(Tensor.Index.Error) {
        let input = rank1Tensor([0.0])
        let result = input.cos()
        #expect(try readElement(from: result, at: 0) == 1.0)
    }

    @Test
    func `tan at zero equals zero`() throws(Tensor.Index.Error) {
        let input = rank1Tensor([0.0])
        let result = input.tan()
        #expect(try readElement(from: result, at: 0) == 0.0)
    }

    @Test
    func `sinh at zero equals zero`() throws(Tensor.Index.Error) {
        let input = rank1Tensor([0.0])
        let result = input.sinh()
        #expect(try readElement(from: result, at: 0) == 0.0)
    }

    @Test
    func `cosh at zero equals one`() throws(Tensor.Index.Error) {
        let input = rank1Tensor([0.0])
        let result = input.cosh()
        #expect(try readElement(from: result, at: 0) == 1.0)
    }

    @Test
    func `tanh at zero equals zero`() throws(Tensor.Index.Error) {
        let input = rank1Tensor([0.0])
        let result = input.tanh()
        #expect(try readElement(from: result, at: 0) == 0.0)
    }
}

extension `Tensor.Operations Tests`.`Tensor Numeric Operations Tests`.Unit {
    @Test
    func `mean of one through four equals two point five`() {
        let input = rank1Tensor([1.0, 2.0, 3.0, 4.0])
        let result = input.mean()
        #expect(result == 2.5)
    }

    @Test
    func `variance of one through five equals two`() {

        let input = rank1Tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        let result = input.variance()
        #expect((result - 2.0).magnitude < elementWiseTolerance)
    }

    @Test
    func `stdev of one through five equals sqrt of two`() {
        let input = rank1Tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        let result = input.stdev()
        let expected = 1.4142135623730951
        #expect((result - expected).magnitude < elementWiseTolerance)
    }

    @Test
    func `two norm of three four equals five`() {

        let input = rank1Tensor([3.0, 4.0])
        let result = input.norm(p: 2.0)
        #expect((result - 5.0).magnitude < elementWiseTolerance)
    }

    @Test
    func `one norm sums absolute values`() {
        let input = rank1Tensor([-1.0, 2.0, -3.0, 4.0])
        let result = input.norm(p: 1.0)
        #expect((result - 10.0).magnitude < elementWiseTolerance)
    }

}

extension `Tensor.Operations Tests`.`Tensor Numeric Operations Tests`.Unit {
    @Test
    func `matrix-vector product computes y equal A x`() {

        let a = rank2Tensor(2, 3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        let x = rank1Tensor([10.0, 20.0, 30.0])

        do throws(Tensor.Broadcast.Error) {
            let y = try a.multiplied(by: x)
            #expect(y.shape.dims[0] == Cardinal(2))
            do throws(Tensor.Index.Error) {
                #expect(try readElement(from: y, at: 0) == 140.0)
                #expect(try readElement(from: y, at: 1) == 320.0)
            } catch {
                #expect(Bool(false), "Unexpected index error: \(error)")
            }
        } catch {
            #expect(Bool(false), "Unexpected broadcast error: \(error)")
        }
    }

    @Test
    func `batched matmul of two 2x3 by two 3x2 produces two 2x2 results`() {

        let a = rank3Tensor(
            2,
            2,
            3,
            [
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
            ]
        )
        let b = rank3Tensor(
            2,
            3,
            2,
            [
                7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
                7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ]
        )
        do throws(Tensor.Broadcast.Error) {
            let c = try a.multiplied(batchedBy: b)
            #expect(c.shape.dims[0] == Cardinal(2))
            #expect(c.shape.dims[1] == Cardinal(2))
            #expect(c.shape.dims[2] == Cardinal(2))
            do throws(Tensor.Index.Error) {
                #expect(try readElement(from: c, at: 0, 0, 0) == 58.0)
                #expect(try readElement(from: c, at: 0, 0, 1) == 64.0)
                #expect(try readElement(from: c, at: 0, 1, 0) == 139.0)
                #expect(try readElement(from: c, at: 0, 1, 1) == 154.0)
                #expect(try readElement(from: c, at: 1, 0, 0) == 58.0)
                #expect(try readElement(from: c, at: 1, 1, 1) == 154.0)
            } catch {
                #expect(Bool(false), "Unexpected index error: \(error)")
            }
        } catch {
            #expect(Bool(false), "Unexpected broadcast error: \(error)")
        }
    }
}

extension `Tensor.Operations Tests`.`Tensor Numeric Operations Tests`.`Edge Case` {
    @Test
    func `matrix-vector multiply with mismatched inner dim throws`() {
        let a = rank2Tensor(2, 3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        let x = rank1Tensor([10.0, 20.0])
        do throws(Tensor.Broadcast.Error) {
            _ = try a.multiplied(by: x)
            #expect(Bool(false), "Expected throw")
        } catch let error {
            switch error {
            case .incompatibleShapes:
                break

            default:
                #expect(Bool(false), "Wrong error variant")
            }
        }
    }

    @Test
    func `batched matmul with mismatched batch sizes throws`() {
        let a = rank3Tensor(
            2,
            2,
            3,
            [
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
            ]
        )
        let b = rank3Tensor(3, 3, 2, Array(repeating: 1.0, count: 18))
        do throws(Tensor.Broadcast.Error) {
            _ = try a.multiplied(batchedBy: b)
            #expect(Bool(false), "Expected throw")
        } catch let error {
            switch error {
            case .incompatibleShapes(let axis, _, _):
                #expect(axis == .zero)

            default:
                #expect(Bool(false), "Wrong error variant")
            }
        }
    }

    @Test
    func `batched matmul with mismatched inner dim throws`() {
        let a = rank3Tensor(
            2,
            2,
            3,
            [
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
            ]
        )
        let b = rank3Tensor(2, 4, 2, Array(repeating: 1.0, count: 16))
        do throws(Tensor.Broadcast.Error) {
            _ = try a.multiplied(batchedBy: b)
            #expect(Bool(false), "Expected throw")
        } catch let error {
            switch error {
            case .incompatibleShapes(let axis, _, _):
                #expect(axis == Cardinal(2 as UInt))

            default:
                #expect(Bool(false), "Wrong error variant")
            }
        }
    }

}

extension `Tensor.Operations Tests`.`Tensor Numeric Operations Tests`.Integration {
    @Test
    func `exp then log returns approximately the input`() throws(Tensor.Index.Error) {
        let input = rank1Tensor([1.0, 2.0, 3.0])
        let roundTrip = input.exp().log()
        let v0 = try readElement(from: roundTrip, at: 0)
        let v1 = try readElement(from: roundTrip, at: 1)
        let v2 = try readElement(from: roundTrip, at: 2)
        #expect((v0 - 1.0).magnitude < elementWiseTolerance)
        #expect((v1 - 2.0).magnitude < elementWiseTolerance)
        #expect((v2 - 3.0).magnitude < elementWiseTolerance)
    }

    @Test
    func `sin squared plus cos squared equals one`() {

        let input = rank1Tensor([0.5, 1.5, 2.5])
        let sines = input.sin()
        let cosines = input.cos()
        do throws(Tensor.Broadcast.Error) {

            let sinSquared = try sines.multiplying(elementWise: sines)
            let cosSquared = try cosines.multiplying(elementWise: cosines)
            let one = try sinSquared.adding(cosSquared)
            do throws(Tensor.Index.Error) {
                let v0 = try readElement(from: one, at: 0)
                let v1 = try readElement(from: one, at: 1)
                let v2 = try readElement(from: one, at: 2)
                #expect((v0 - 1.0).magnitude < elementWiseTolerance)
                #expect((v1 - 1.0).magnitude < elementWiseTolerance)
                #expect((v2 - 1.0).magnitude < elementWiseTolerance)
            } catch {
                #expect(Bool(false), "Unexpected index error: \(error)")
            }
        } catch {
            #expect(Bool(false), "Unexpected broadcast error: \(error)")
        }
    }

    @Test
    func `stdev squared equals variance`() {
        let input = rank1Tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        let v = input.variance()
        let s = input.stdev()
        #expect((s * s - v).magnitude < elementWiseTolerance)
    }
}

extension `Tensor.Operations Tests`.`Tensor Numeric Operations Tests`.`Edge Case` {
    @Test
    func `the mean, variance and deviation of an empty tensor are not a number`() {
        #expect(rank1Tensor([]).mean().isNaN)
        #expect(rank1Tensor([]).variance().isNaN)
        #expect(rank1Tensor([]).stdev().isNaN)
    }
}

extension `Tensor.Operations Tests`.`Tensor Value Operations Tests`.`Edge Case` {
    @Test
    func `a linear offset is refused one past the largest magnitude`() throws {
        let largest = Difference.positive(.init(Cardinal(UInt.max)))
        let position = Tensor.Index.Position<2>([1, 1])

        #expect(try position.linearize(strides: Tensor.Strides([largest, .zero])) == largest)
        #expect(throws: Difference.Error.overflow) {
            try position.linearize(strides: Tensor.Strides([largest, .one]))
        }
        #expect(throws: Difference.Error.overflow) {
            try Tensor.Index.Position<2>([2, 1]).linearize(strides: Tensor.Strides([largest, .zero]))
        }
    }

    @Test
    func `a negative stride moves a linear offset back`() throws {
        let strides = Tensor.Strides<2>([.positive(.init(Cardinal(7))), .negative(.init(Cardinal(2)))])

        #expect(try Tensor.Index.Position<2>([1, 3]).linearize(strides: strides) == .one)
    }
}
