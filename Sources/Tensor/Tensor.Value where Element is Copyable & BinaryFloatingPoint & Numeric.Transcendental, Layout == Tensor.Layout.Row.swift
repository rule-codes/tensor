public import Numeric

extension Tensor.Value
where
    Element: Copyable & BinaryFloatingPoint & Numeric.Transcendental,
    Layout == Tensor.Layout.Row
{

    @inlinable
    public func norm(p: Element) -> Element {
        var total = Element.zero
        forEach { element in
            total += Element._pow(element.magnitude, p)
        }
        return Element._pow(total, 1 / p)
    }

    @inlinable
    public func stdev() -> Element {
        Element._sqrt(self.variance())
    }
}
