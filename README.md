# # More Steps or Harder Steps? 
# The step-size tradeoff in learned forecasts of chaotic systems

Machine-learning weather models forecast by feeding their own predictions back into themselves. Taking small steps steps means having to take many steps, so errors compound more often; large steps mean fewer steps, but each one is harder to learn. Leading models have made opposite choices: GraphCast uses a fixed 6-hour step, while Pangu-Weather combines models with steps of up to 24 hours to reduce the number of steps ("hierarchical temporal aggregation"). 

This project studies that tradeoff in the Lorenz '63 system. We fit polynomial models at seven step sizes, measure each model's one-step error, and compare how forecast error grows with lead time. To test whether the results depend only on the size of each step's error, we compare each model against a "random-error twin" that adds random errors of the same size to the exact dynamics.

