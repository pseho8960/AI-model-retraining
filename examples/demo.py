"""Synthetic demonstration; no external model bank required."""
import numpy as np
from retraining import ActionPolicy, compute, membership_weights

def main():
    ids, a = membership_weights([0,1],[1,2])
    labels = np.array([0,1,1])[ids]
    probabilities = np.array([.7,.6,.2])[ids]
    leaves = np.array([[1,2],[3,2],[1,4]])[ids]
    result = compute([.4,.6], [[1,4],[1,2]], probabilities, labels, leaves, a)
    print(result.summary())
    policy = ActionPolicy()
    for t, (m, v) in enumerate([("A",.001),("A",.002),("B",.00001),
                                ("B",.00003),("B",.00005)]):
        print(t,m,policy.observe(m,t,v))

if __name__ == "__main__":
    main()
