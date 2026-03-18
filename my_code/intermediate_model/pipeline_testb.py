from pipeline import prepare_data_b, run_model_b_pipeline


def main():
    prepared_b = prepare_data_b()
    run_model_b_pipeline(prepared_b)


if __name__ == "__main__":
    main()
