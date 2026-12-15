# ============================================================
# RISK ENGINE V1
# Experimental decision policy
# ============================================================

REVIEW_THRESHOLD = 0.50
BLOCK_THRESHOLD = 0.90


def get_risk_decision(fraud_score):
    """
    Convert a fraud risk score into an experimental decision.

    Parameters
    ----------
    fraud_score : float
        Model risk score between 0 and 1.

    Returns
    -------
    dict
        Risk level and recommended simulated action.
    """

    if not 0 <= fraud_score <= 1:
        raise ValueError(
            "Fraud score must be between 0 and 1."
        )

    if fraud_score >= BLOCK_THRESHOLD:
        return {
            "risk_level": "HIGH",
            "decision": "BLOCK"
        }

    elif fraud_score >= REVIEW_THRESHOLD:
        return {
            "risk_level": "MEDIUM",
            "decision": "REVIEW"
        }

    else:
        return {
            "risk_level": "LOW",
            "decision": "APPROVE"
        }