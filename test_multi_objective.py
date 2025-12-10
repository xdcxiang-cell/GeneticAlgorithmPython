# -*- coding: utf-8 -*-
import pygad
import numpy

# 定义适应度函数
def fitness_func(ga_instance, solution, solution_idx):
    # 简单的测试适应度函数：求和
    fitness = numpy.sum(solution)
    return fitness

# 准备基因空间
gene_space = {'low': 0, 'high': 10}

# 创建GA实例
try:
    # 先检查fitness_func参数数量
    print("fitness_func.__code__.co_argcount =", fitness_func.__code__.co_argcount)
    
    ga_instance = pygad.GA(
        num_generations=30,
        num_parents_mating=5,
        fitness_func=fitness_func,
        sol_per_pop=20,
        num_genes=5,
        gene_space=gene_space,
        parent_selection_type="sss",
        crossover_type="single_point",
        mutation_type="random",
        mutation_percent_genes=10
    )
    print("GA instance created successfully. valid_parameters =", ga_instance.valid_parameters)
    print("generations_completed =", ga_instance.generations_completed)
    print("run_completed =", ga_instance.run_completed)
    
    # 检查更多属性
    print("num_generations =", ga_instance.num_generations)
    print("num_parents_mating =", ga_instance.num_parents_mating)
    print("sol_per_pop =", ga_instance.sol_per_pop)
    print("num_genes =", ga_instance.num_genes)
    print("parent_selection_type =", ga_instance.parent_selection_type)
    print("crossover_type =", ga_instance.crossover_type)
    print("mutation_type =", ga_instance.mutation_type)
    print("mutation_percent_genes =", ga_instance.mutation_percent_genes)
    
    # 运行GA
    try:
        ga_instance.run()
    except Exception as e:
        print("Error running GA:", str(e))
except Exception as e:
    print("Error creating GA instance:", str(e))

# 打印结果
ga_instance.plot_fitness()

# 输出最终Pareto前沿
final_pareto = ga_instance.calculate_pareto_front(ga_instance.last_generation_fitness)
print("\nFinal Pareto Front ({0} individuals):".format(len(final_pareto)))
for idx, ind in enumerate(final_pareto):
    print("Individual {0}: fitness={1:.2f}, time={2:.2f}ms, diversity={3:.4f}".format(
        idx+1, ind['fitness'], ind['time'], ind['diversity']))