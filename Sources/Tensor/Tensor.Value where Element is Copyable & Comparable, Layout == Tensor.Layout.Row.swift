public import Buffer_Linear
public import Memory
public import Memory_Allocator
public import Storage

extension Tensor.Value
where
    Element: Copyable & Comparable,
    Layout == Tensor.Layout.Row
{

    @inlinable
    public func minimum() -> Element? {
        var current: Element? = nil
        self._storage.forEach { element in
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
        self._storage.forEach { element in
            if let c = current {
                if element > c { current = element }
            } else {
                current = element
            }
        }
        return current
    }
}
