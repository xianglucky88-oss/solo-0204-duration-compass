"""Sample one normalized categorical distribution from a caller-owned RNG."""


def categorical(probabilities, random):
    choice = random.random()
    last = None
    for index, weight in enumerate(probabilities):
        if weight:
            last = index
            if choice < weight:
                return index
            choice -= weight
    if last is None:
        raise ValueError("no categorical mass")
    return last
