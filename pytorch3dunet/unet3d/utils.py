def number_of_features_per_level(init_channel_number: int, num_levels: int) -> list:
    """Computes the number of features at each level of the UNet"""
    return [init_channel_number * 2**k for k in range(num_levels)]
