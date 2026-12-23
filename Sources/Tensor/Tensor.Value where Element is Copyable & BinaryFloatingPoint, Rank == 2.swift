extension Tensor.Value
where
    Element: Copyable & BinaryFloatingPoint,
    Rank == 2
{

    @inlinable
    public func factorization() throws(Tensor.Factorization<Element>.Error) -> Tensor.Factorization<Element> {
        try Tensor.Factorization(self)
    }
}
