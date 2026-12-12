public import Buffer
public import Buffer_Linear
public import Cardinal
public import Memory
public import Ordinal
public import Storage
public import Tagged

extension Tensor.Value
where
    Element: Copyable & Swift::Numeric,
    Layout == Tensor.Layout.Row,
    Rank == 3
{

    @inlinable
    public func multiplied(
        batchedBy other: borrowing Tensor.Value<Element, 3, Layout>
    ) throws(Tensor.Broadcast.Error) -> Tensor.Value<Element, 3, Tensor.Layout.Row> {
        let batchA = self.shape.dims[0]
        let m = self.shape.dims[1]
        let p = self.shape.dims[2]
        let batchB = other.shape.dims[0]
        let pOther = other.shape.dims[1]
        let n = other.shape.dims[2]

        if batchA != batchB {
            throw .incompatibleShapes(axis: .zero, lhs: batchA, rhs: batchB)
        }
        if p != pOther {
            throw .incompatibleShapes(axis: Cardinal(2 as UInt), lhs: p, rhs: pOther)
        }

        var resultDims = InlineArray<3, Cardinal>(repeating: .zero)
        resultDims[0] = batchA
        resultDims[1] = m
        resultDims[2] = n
        let resultShape = Tensor.Shape<3>(resultDims)

        var storage = Buffer<
            Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>
        >.Linear(
            minimumCapacity: Tagged<Element, Cardinal>(_unchecked: resultShape.count)
        )

        let bInt = Int(bitPattern: batchA)
        let mInt = Int(bitPattern: m)
        let pInt = Int(bitPattern: p)
        let nInt = Int(bitPattern: n)

        for b in 0..<bInt {
            for i in 0..<mInt {
                for k in 0..<nInt {
                    var accumulator = Element.zero
                    for j in 0..<pInt {

                        var aPositions = InlineArray<3, Ordinal>(repeating: Ordinal(0))
                        aPositions[0] = Ordinal(UInt(bitPattern: b))
                        aPositions[1] = Ordinal(UInt(bitPattern: i))
                        aPositions[2] = Ordinal(UInt(bitPattern: j))
                        let aPosition = Tensor.Index.Position<3>(aPositions)

                        var bPositions = InlineArray<3, Ordinal>(repeating: Ordinal(0))
                        bPositions[0] = Ordinal(UInt(bitPattern: b))
                        bPositions[1] = Ordinal(UInt(bitPattern: j))
                        bPositions[2] = Ordinal(UInt(bitPattern: k))
                        let bPosition = Tensor.Index.Position<3>(bPositions)

                        let aValue: Element
                        let bValue: Element
                        do throws(Tensor.Index.Error) {
                            aValue = try self.element(at: aPosition)
                            bValue = try other.element(at: bPosition)
                        } catch {
                            preconditionFailure(
                                "batched matmul positions are in-bounds by construction"
                            )
                        }
                        accumulator += aValue * bValue
                    }
                    storage.append(accumulator)
                }
            }
        }

        return Tensor.Value<Element, 3, Tensor.Layout.Row>(
            shape: resultShape,
            strides: Tensor.Strides<3>(rowMajor: resultShape),
            storage: storage
        )
    }
}
