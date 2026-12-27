public import Buffer_Linear
public import Memory
public import Storage

extension Tensor.Value
where
    Element: Copyable & AdditiveArithmetic,
    Layout == Tensor.Layout.Row
{

    @inlinable
    public func adding(
        _ other: borrowing Tensor.Value<Element, Rank, Layout>
    ) throws(Tensor.Broadcast.Error) -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
        try combined(with: other) { $0 + $1 }
    }

    @inlinable
    public func subtracting(
        _ other: borrowing Tensor.Value<Element, Rank, Layout>
    ) throws(Tensor.Broadcast.Error) -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
        try combined(with: other) { $0 - $1 }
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
