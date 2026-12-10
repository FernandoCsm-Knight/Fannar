"""Compatibility entry point. The CNN example now uses MNIST."""

if __package__:
    from .image_mnist_cnn import main
else:
    from image_mnist_cnn import main


if __name__ == "__main__":
    main()
