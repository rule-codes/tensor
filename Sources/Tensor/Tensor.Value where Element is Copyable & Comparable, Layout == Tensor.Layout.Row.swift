extension Tensor.Value
where
    Element: Copyable & Comparable,
    Layout == Tensor.Layout.Row
{

    @inlinable
    public func minimum() -> Element? {
        var current: Element? = nil
        forEach { element in
            if let c = current {
                if element < c { current = element }
            } else {
                current = element
            }
        }
        return current
    }

    @inlinable
    public func maximum() -> Element? {
        var current: Element? = nil
        forEach { element in
            if let c = current {
                if element > c { current = element }
            } else {
                current = element
            }
        }
        return current
    }
}
