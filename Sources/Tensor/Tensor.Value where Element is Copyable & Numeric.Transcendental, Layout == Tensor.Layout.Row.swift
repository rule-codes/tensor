public import Numeric

extension Tensor.Value
where
    Element: Copyable & Numeric.Transcendental,
    Layout == Tensor.Layout.Row
{

    @inlinable
    public func cos() -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
        self.map { (x: Element) -> Element in Element._cos(x) }
    }

    @inlinable
    public func cosh() -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
        self.map { (x: Element) -> Element in Element._cosh(x) }
    }

    @inlinable
    public func exp() -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
        self.map { (x: Element) -> Element in Element._exp(x) }
    }

    @inlinable
    public func log() -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
        self.map { (x: Element) -> Element in Element._log(x) }
    }

    @inlinable
    public func sin() -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
        self.map { (x: Element) -> Element in Element._sin(x) }
    }

    @inlinable
    public func sinh() -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
        self.map { (x: Element) -> Element in Element._sinh(x) }
    }

    @inlinable
    public func sqrt() -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
        self.map { (x: Element) -> Element in Element._sqrt(x) }
    }

    @inlinable
    public func tan() -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
        self.map { (x: Element) -> Element in Element._tan(x) }
    }

    @inlinable
    public func tanh() -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
        self.map { (x: Element) -> Element in Element._tanh(x) }
    }
}
