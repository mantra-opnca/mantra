"""What a request's coordinate is about, by the ids the model declares (issue #507): the one place
the evidence scripts write a target, so none builds a coordinate label."""


def parameter(identifier):
    """A fixed effect or residual parameter."""
    return {"kind": "parameter", "id": identifier}


def covariance(effects, row, column):
    """The variance of one random effect, or the covariance of two, by position in `effects`."""
    if row == column:
        return {"kind": "variance", "effect": effects[row]}
    return {"kind": "covariance", "effects": [effects[row], effects[column]]}


def covariance_factor(effects, row, column):
    """The same place of the covariance's lower Cholesky factor, which a chart coordinate holds."""
    return {"kind": "covariance_factor", "effects": [effects[row], effects[column]]}


def omega_point(block):
    """Every variance and covariance of a declared random-effect block, by value."""
    effects, matrix = block["effects"], block["covariance"]
    return [{"target": covariance(effects, a, b), "natural_value": matrix[a][b]}
            for a in range(len(effects)) for b in range(a + 1)]
