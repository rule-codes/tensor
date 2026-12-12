public import Buffer_Linear
public import Cardinal
public import Memory
public import Storage

extension Tensor.Value
where
    Element: Copyable & BinaryFloatingPoint,
    Layout == Tensor.Layout.Row
{

    @inlinable
    public func mean() -> Element {
        precondition(self.shape.count != .zero, "mean() of an empty tensor is undefined")
        let total: Element = self.sum()

        let count = Element(Int(bitPattern: self.shape.count))
        return total / count
    }

    @inlinable
    public func variance() -> Element {
        precondition(self.shape.count != .zero, "variance() of an empty tensor is undefined")
        let m: Element = self.mean()
        var total = Element.zero
        self._storage.forEach { element in
            let deviation = element - m
            total += deviation * deviation
        }
        let count = Element(Int(bitPattern: self.shape.count))
        return total / count
    }
}
