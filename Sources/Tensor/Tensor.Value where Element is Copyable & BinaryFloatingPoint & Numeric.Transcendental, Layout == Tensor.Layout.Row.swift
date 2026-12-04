public import Numeric

extension Tensor.Value
where
    Element: Copyable & BinaryFloatingPoint & Numeric.Transcendental,
    Layout == Tensor.Layout.Row
{

    @inlinable
    public func norm(p: Element) -> Element {
        let raised: Tensor.Value<Element, Rank, Tensor.Layout.Row> =
            self.map { (x: Element) -> Element in
                let absolute = x.magnitude
                return Element._pow(absolute, p)
            }
        let total: Element = raised.sum()
        return Element._pow(total, 1 / p)
    }

    @inlinable
    public func stdev() -> Element {
        Element._sqrt(self.variance())
    }
}
