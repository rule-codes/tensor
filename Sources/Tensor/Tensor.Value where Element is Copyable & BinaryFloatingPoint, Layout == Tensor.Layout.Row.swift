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
        var total = Element.zero
        self._storage.forEach { element in
            total += element
        }
        return total / Element(Int(bitPattern: _shape.count))
    }

    @inlinable
    public func variance() -> Element {
        let mean = mean()
        var total = Element.zero
        self._storage.forEach { element in
            let deviation = element - mean
            total += deviation * deviation
        }
        return total / Element(Int(bitPattern: _shape.count))
    }
}
