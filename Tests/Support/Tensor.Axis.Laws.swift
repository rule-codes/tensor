import Cardinal
public import Tensor

extension Tensor.Axis {

    public enum Laws {}
}

extension Tensor.Axis.Laws {

    public static func constancy<A: Tensor.Axis.`Protocol`>(_ axis: A.Type) -> Bool {
        let first = A.size
        return A.size == first
    }
}
