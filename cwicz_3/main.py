from cardio_experiments import run_id3_experiments, run_random_forest_experiments


def main():
    #for i in range(5):
       # print(f"\n=== RUN {i + 1}/5 ===")
       # best_depth = run_id3_experiments()
    best_depth = 4
    for j in range(3):
        print(f"\n=== RANDOM FOREST RUN {j + 1}/3 ===")
        run_random_forest_experiments(best_depth)


if __name__ == "__main__":
    main()
