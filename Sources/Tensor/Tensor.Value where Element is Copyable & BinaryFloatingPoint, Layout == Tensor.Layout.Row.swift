public import Cardinal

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
        let squaredDeviations: Tensor.Value<Element, Rank, Tensor.Layout.Row> =
            self.map { (x: Element) -> Element in
                let deviation = x - m
                return deviation * deviation
            }
        let total: Element = squaredDeviations.sum()
        let count = Element(Int(bitPattern: self.shape.count))
        return total / count
    }
}
