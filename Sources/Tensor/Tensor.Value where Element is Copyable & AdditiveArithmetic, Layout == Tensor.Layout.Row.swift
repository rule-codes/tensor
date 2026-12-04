public import Buffer
public import Buffer_Linear
public import Cardinal
public import Difference
public import Index
public import Memory
public import Memory_Allocator
public import Memory_Allocator_Protocol
public import Ordinal
public import Polarity
public import Storage
public import Tagged

extension Tensor.Value
where
    Element: Copyable & AdditiveArithmetic,
    Layout == Tensor.Layout.Row
{

    @inlinable
    public func adding(
        _ other: borrowing Tensor.Value<Element, Rank, Layout>
    ) throws(Tensor.Broadcast.Error) -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
        let aligned = try Tensor.Broadcast.align(self._shape, other._shape)
        let count = aligned.count
        var newStorage = Buffer<
            Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>
        >.Linear(
            minimumCapacity: Tagged<Element, Cardinal>(_unchecked: count)
        )

        let lhsStrides = Tensor.Broadcast.strides(of: self._shape, aligned: aligned)
        let rhsStrides = Tensor.Broadcast.strides(of: other._shape, aligned: aligned)
        let n: Int
        do throws(Cardinal.Error) {
            n = try Int(count)
        } catch {
            preconditionFailure("Tensor extent exceeds Int.max")
        }
        (0..<n).forEach { i in
            let position = Tensor.Broadcast.position(ofLinearIndex: Ordinal(UInt(i)), in: aligned)
            let lhsOffset = position.linearize(strides: lhsStrides)
            let rhsOffset = position.linearize(strides: rhsStrides)
            precondition(lhsOffset.polarity != .negative && rhsOffset.polarity != .negative)
            let lhsIdx = Index<Element>(_unchecked: Ordinal(lhsOffset.magnitude.value))
            let rhsIdx = Index<Element>(_unchecked: Ordinal(rhsOffset.magnitude.value))
            newStorage.append(self._storage[lhsIdx] + other._storage[rhsIdx])
        }
        return Tensor.Value<Element, Rank, Tensor.Layout.Row>(
            shape: aligned,
            strides: Tensor.Strides<Rank>(rowMajor: aligned),
            storage: newStorage
        )
    }

    @inlinable
    public func subtracting(
        _ other: borrowing Tensor.Value<Element, Rank, Layout>
    ) throws(Tensor.Broadcast.Error) -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
        let aligned = try Tensor.Broadcast.align(self._shape, other._shape)
        let count = aligned.count
        var newStorage = Buffer<
            Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>
        >.Linear(
            minimumCapacity: Tagged<Element, Cardinal>(_unchecked: count)
        )

        let lhsStrides = Tensor.Broadcast.strides(of: self._shape, aligned: aligned)
        let rhsStrides = Tensor.Broadcast.strides(of: other._shape, aligned: aligned)
        let n: Int
        do throws(Cardinal.Error) {
            n = try Int(count)
        } catch {
            preconditionFailure("Tensor extent exceeds Int.max")
        }
        (0..<n).forEach { i in
            let position = Tensor.Broadcast.position(ofLinearIndex: Ordinal(UInt(i)), in: aligned)
            let lhsOffset = position.linearize(strides: lhsStrides)
            let rhsOffset = position.linearize(strides: rhsStrides)
            precondition(lhsOffset.polarity != .negative && rhsOffset.polarity != .negative)
            let lhsIdx = Index<Element>(_unchecked: Ordinal(lhsOffset.magnitude.value))
            let rhsIdx = Index<Element>(_unchecked: Ordinal(rhsOffset.magnitude.value))
            newStorage.append(self._storage[lhsIdx] - other._storage[rhsIdx])
        }
        return Tensor.Value<Element, Rank, Tensor.Layout.Row>(
            shape: aligned,
            strides: Tensor.Strides<Rank>(rowMajor: aligned),
            storage: newStorage
        )
    }

    @inlinable
    public func sum() -> Element {
        var total = Element.zero

        self._storage.forEach { element in
            total += element
        }
        return total
    }
}
