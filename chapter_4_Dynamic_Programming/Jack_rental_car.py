import numpy as np
from math import exp, factorial
from functools import lru_cache

def poisson_pmf(n, lambd):
    return (lambd**n/factorial(n)) * exp(-lambd)


class JacksCarRental:
    def __init__(self, max_cars = 20,
        max_move = 5,
        rent_reward = 10,
        move_cost = 2,
        gamma = 0.9,
        lambda_rent = (3, 4),
        lambda_return = (3, 2),
        poisson_cutoff = 11
    ):
        self.max_cars = max_cars
        self.rent_reward = rent_reward
        self.move_cost = move_cost
        self.gamma = gamma
        self.lambda_rent = lambda_rent
        self.lambda_return = lambda_return
        self.poisson_cutoff = 11

        self.states = [(i, j) for i in range(max_cars + 1) for j in range(max_cars + 1)]


    def valid_actions(self, state):
        n1, n2 = state
        actions = []

        for a in range(-self.max_move, self.max_move+1):
            if a>0 and n1-a>=0:
                actions.append(a)
            elif a<0 and n2+a>=0:
                actions.append(a)
            else:
                actions.append(a)

    # @lru_cache(None)
    def expected_return(self, state, action, V):
        n1, n2 = state

        # overnight move
        n1 -= action
        n2 += action

        # move costs
        total_return = -self.move_cost*abs(action)


        for rent1 in range(self.poisson_cutoff):
            for rent2 in range(self.poisson_cutoff):

                rent_prob = poisson_pmf(rent1, self.lambda_rent[0])* poisson_pmf(rent2, self.lambda_rent[1])

                real_rent1 = min(n1, rent1)*10 
                real_rent2 = min(n2, rent2)*10

                reward = self.rent_reward*(real_rent1 + real_rent2)

                cars1_after_rent = n1 - real_rent1
                cars2_after_rent = n2 - real_rent2

                for ret1 in range(self.poisson_cutoff):
                    for ret2 in range(self.poisson_cutoff):

                        return_prob = poisson_pmf(ret1, self.lambda_return[0])*  poisson_pmf(ret2, self.lambda_return[1])

                        cars1_final = min(cars1_after_rent+ret1, self.max_cars)
                        cars2_final = min(cars2_after_rent+ret2, self.max_cars)

                        prob = rent_prob*return_prob

                        total_return += prob*(reward + self.gamma*V[cars1_final, cars2_final])

        return total_return



