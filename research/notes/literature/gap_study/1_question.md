# 1. What exactly do we ask?

**The job:** write the top question so that an experiment can answer it with yes or no.

- Fix the meaning of "cannot". It has three levels at least: one pursuer loses against the best
  evader, no plan of one pursuer beats a fixed evader, or training does not find the plan in the
  given steps.
- Fix what the swarm must beat: one pursuer, and also three copies of one pursuer that do not
  work together.
- Fix what a fair comparison is. The user's rule: the setup makes it no easier and no harder for
  the swarm. What more drones bring by themselves stays: more nets, and more collisions.
- Say what game theory asks here: the result when both sides play their best.

**Raw material:** the user's words in the README, the task specs of `chase`, Chen et al. 2016,
Pierson et al. 2017, Lanctot et al. 2017.

**Done when:** the question is one sentence, each level of "cannot" has its measure, and the
file says which result means yes and which means no.

## Result
