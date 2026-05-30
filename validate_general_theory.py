import numpy as np

from dataset_api import compute_single_contact_torque


def validate_average_contact_equivalence(num_tests=1000, seed=7):
    """
    Validate the algebra that connects the old two-contact midpoint view to
    the generalized single-contact moment field.

    The current pipeline exports individual contact moments. If two contacts
    A and B are later averaged by a downstream consumer, their average moment
    equals the moment at the midpoint:

        (tau_A + tau_B) / 2 == tau_((A + B) / 2)
    """
    rng = np.random.default_rng(seed)
    weight = np.array([0.0, -9.81, 0.0], dtype=np.float64)

    for i in range(num_tests):
        com = rng.uniform(-0.5, 0.5, size=3)
        point_a = rng.uniform(-1.0, 1.0, size=3)
        point_b = rng.uniform(-1.0, 1.0, size=3)

        torque_a = compute_single_contact_torque(point_a, com, weight)
        torque_b = compute_single_contact_torque(point_b, com, weight)
        averaged_single_contacts = (torque_a + torque_b) / 2.0

        midpoint = (point_a + point_b) / 2.0
        midpoint_torque = compute_single_contact_torque(midpoint, com, weight)

        if not np.allclose(averaged_single_contacts, midpoint_torque, atol=1e-10):
            raise AssertionError(
                "Average-contact equivalence failed on iteration "
                f"{i}: {averaged_single_contacts} != {midpoint_torque}"
            )

    print(f"Validated {num_tests} randomized generalized contact scenarios.")
    print("Average of two single-contact moments matches the midpoint moment.")
    return True


if __name__ == "__main__":
    validate_average_contact_equivalence()
