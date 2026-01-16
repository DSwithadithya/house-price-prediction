from sklearn.linear_model import Ridge

def get_model(alpha=0.1):
    return Ridge(alpha=alpha)
