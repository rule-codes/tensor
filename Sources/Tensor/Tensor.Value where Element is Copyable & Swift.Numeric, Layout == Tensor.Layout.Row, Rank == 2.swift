public import Buffer
public import Buffer_Linear
public import Cardinal
public import Difference
public import Index
public import Memory
public import Ordinal
public import Storage
public import Tagged

extension Tensor.Value
where
    Element: Copyable & Swift::Numeric,
    Layout == Tensor.Layout.Row,
    Rank == 2
{

    @inlinable
    public func multiplied(
        by other: borrowing Tensor.Value<Element, 2, Layout>
    ) throws(Tensor.Broadcast.Error) -> Tensor.Value<Element, 2, Tensor.Layout.Row> {
        let m = self._shape.dims[0]
        let p = self._shape.dims[1]
        let pOther = other._shape.dims[0]
        let n = other._shape.dims[1]
        if p != pOther {
            throw .incompatibleShapes(axis: .one, lhs: p, rhs: pOther)
        }

        var resultDims = InlineArray<2, Cardinal>(repeating: .zero)
        resultDims[0] = m
        resultDims[1] = n
        let resultShape = Tensor.Shape<2>(resultDims)
        let total = resultShape.count

        var storage = Buffer<
            Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>
        >.Linear(
            minimumCapacity: Tagged<Element, Cardinal>(_unchecked: total)
        )

        let mInt: Int
        do throws(Cardinal.Error) {
            mInt = try Int(m)
        } catch {
            preconditionFailure("Tensor extent exceeds Int.max")
        }
        let pInt: Int
        do throws(Cardinal.Error) {
            pInt = try Int(p)
        } catch {
            preconditionFailure("Tensor extent exceeds Int.max")
        }
        let nInt: Int
        do throws(Cardinal.Error) {
            nInt = try Int(n)
        } catch {
            preconditionFailure("Tensor extent exceeds Int.max")
        }
        let aRowStride: Int
        do throws(Difference.Error) {
            aRowStride = try Int(self._strides.values[0])
        } catch {
            preconditionFailure("Strides of a constructed tensor are representable as Int: \(error)")
        }
        let aColStride: Int
        do throws(Difference.Error) {
            aColStride = try Int(self._strides.values[1])
        } catch {
            preconditionFailure("Strides of a constructed tensor are representable as Int: \(error)")
        }
        let bRowStride: Int
        do throws(Difference.Error) {
            bRowStride = try Int(other._strides.values[0])
        } catch {
            preconditionFailure("Strides of a constructed tensor are representable as Int: \(error)")
        }
        let bColStride: Int
        do throws(Difference.Error) {
            bColStride = try Int(other._strides.values[1])
        } catch {
            preconditionFailure("Strides of a constructed tensor are representable as Int: \(error)")
        }

        for i in 0..<mInt {
            for k in 0..<nInt {
                var accumulator = Element.zero
                for j in 0..<pInt {

                    let aOffset = i * aRowStride + j * aColStride
                    let bOffset = j * bRowStride + k * bColStride
                    precondition(aOffset >= 0 && bOffset >= 0)
                    let aIdx = Index<Element>(_unchecked: Ordinal(UInt(aOffset)))
                    let bIdx = Index<Element>(_unchecked: Ordinal(UInt(bOffset)))
                    accumulator += self._storage[aIdx] * other._storage[bIdx]
                }
                storage.append(accumulator)
            }
        }

        return Tensor.Value<Element, 2, Tensor.Layout.Row>(
            shape: resultShape,
            strides: Tensor.Strides<2>(rowMajor: resultShape),
            storage: storage
        )
    }

    @inlinable
    public func multiplied(
        by vector: borrowing Tensor.Value<Element, 1, Layout>
    ) throws(Tensor.Broadcast.Error) -> Tensor.Value<Element, 1, Tensor.Layout.Row> {
        let m = self.shape.dims[0]
        let n = self.shape.dims[1]
        let vectorLength = vector.shape.dims[0]

        if n != vectorLength {
            throw .incompatibleShapes(axis: .one, lhs: n, rhs: vectorLength)
        }

        var resultDims = InlineArray<1, Cardinal>(repeating: .zero)
        resultDims[0] = m
        let resultShape = Tensor.Shape<1>(resultDims)

        var storage = Buffer<
            Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>
        >.Linear(
            minimumCapacity: Tagged<Element, Cardinal>(_unchecked: m)
        )

        let mInt: Int
        do throws(Cardinal.Error) {
            mInt = try Int(m)
        } catch {
            preconditionFailure("Tensor extent exceeds Int.max")
        }
        let nInt: Int
        do throws(Cardinal.Error) {
            nInt = try Int(n)
        } catch {
            preconditionFailure("Tensor extent exceeds Int.max")
        }
        let aRowStride: Int
        let aColStride: Int
        let xStride: Int
        do throws(Difference.Error) {
            aRowStride = try Int(self._strides.values[0])
            aColStride = try Int(self._strides.values[1])
            xStride = try Int(vector._strides.values[0])
        } catch {
            preconditionFailure("Strides of a constructed tensor are representable as Int: \(error)")
        }

        for i in 0..<mInt {
            var accumulator = Element.zero
            for j in 0..<nInt {
                let aOffset = i * aRowStride + j * aColStride
                let xOffset = j * xStride
                precondition(aOffset >= 0 && xOffset >= 0)
                let aIdx = Index<Element>(_unchecked: Ordinal(UInt(aOffset)))
                let xIdx = Index<Element>(_unchecked: Ordinal(UInt(xOffset)))
                accumulator += self._storage[aIdx] * vector._storage[xIdx]
            }
            storage.append(accumulator)
        }

        return Tensor.Value<Element, 1, Tensor.Layout.Row>(
            shape: resultShape,
            strides: Tensor.Strides<1>(rowMajor: resultShape),
            storage: storage
        )
    }
}
