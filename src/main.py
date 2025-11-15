# Possível design da nossa API
def train():
    """TODO"""
    from layertrons import utils

    dataset = utils.get_dataset("datasets/example_dataset.data")

    # batch_size: precisa ser o número de amostras do dataset.
    # Talvez tornar isso parametrizável.
    batch_size = 16

    # Algo do tipo é interessante.
    # train, validation, test = layertrons.load_data()


if __name__ == "__main__":
    train()
