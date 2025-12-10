# -*- coding: utf-8 -*-
import pygad
import numpy
import time

def fitness_func(ga_instance, solution, solution_idx):
    # Simple test fitness function
    fitness_score = numpy.sum(solution * numpy.array([0.2, 0.3, 0.3, 0.2]))
    # Simulate time cost
    time_cost = numpy.sum(solution) * 0.1
    # Simulate diversity score
    diversity_score = numpy.random.uniform(0, 1)
    
    # Return a composite fitness score for compatibility with existing GA implementation
    # You can adjust the weights based on your priorities
    composite_score = fitness_score + diversity_score - time_cost
    return composite_score

ga_instance = pygad.GA(num_generations=30,
                       num_parents_mating=4,
                       fitness_func=fitness_func,
                       sol_per_pop=8,
                       num_genes=4,
                       parent_selection_type="sss",
                       crossover_type="single_point",
                       mutation_type="random",
                       mutation_percent_genes=10)

ga_instance.run()

# 打印最终结果
solution, solution_fitness, solution_idx = ga_instance.best_solution()
print("\nFinal solution:", solution)
print("\nFinal solution fitness:", solution_fitness)

# 输出最后一代的Pareto前沿
final_pareto = ga_instance.calculate_pareto_front(ga_instance.last_generation_fitness)
print("\nFinal Pareto front size: {}".format(len(final_pareto)))
