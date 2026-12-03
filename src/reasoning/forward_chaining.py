
"""
CampusBot AI - Forward Chaining Reasoning Engine

Uses facts and IF-THEN rules to make robot decisions.
"""


# Knowledge base: rules the robot can use.
RULES = [
    {
        "name": "Emergency Stop Rule",
        "conditions": {"emergency_stop": True},
        "conclusion": "STOP"
    },
    {
        "name": "Destination Reached Rule",
        "conditions": {"destination_reached": True},
        "conclusion": "DELIVERY_COMPLETE"
    },
    {
        "name": "Very Close Obstacle Rule",
        "conditions": {"obstacle_level": "VERY_CLOSE"},
        "conclusion": "STOP"
    },
    {
        "name": "Nearby Obstacle Rule",
        "conditions": {"obstacle_level": "NEAR"},
        "conclusion": "SLOW"
    },
    {
        "name": "Clear Path Rule",
        "conditions": {"obstacle_level": "CLEAR"},
        "conclusion": "NORMAL_SPEED"
    }
]


def forward_chain(initial_facts):
    """
    Apply rules repeatedly until no new conclusions are produced.

    Args:
        initial_facts: Dictionary containing information about the robot.

    Returns:
        Dictionary containing the original facts and inferred conclusions.
    """

    # Make a copy so the original facts are not modified.
    facts = initial_facts.copy()

    # Store the rules that successfully fire.
    fired_rules = []

    # Continue reasoning while new conclusions are being produced.
    new_fact_found = True

    while new_fact_found:

        new_fact_found = False

        for rule in RULES:

            # Check whether all conditions of the rule are satisfied.
            conditions_match = all(
                facts.get(key) == value
                for key, value in rule["conditions"].items()
            )

            if conditions_match:

                conclusion = rule["conclusion"]

                # Add the conclusion only if it is not already present.
                if conclusion not in facts.get("conclusions", []):

                    facts.setdefault("conclusions", []).append(conclusion)

                    fired_rules.append(rule["name"])

                    new_fact_found = True

    return {
        "facts": facts,
        "fired_rules": fired_rules
    }
