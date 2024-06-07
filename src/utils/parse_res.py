import os
import pandas as pd

def get_best_epe_action(action_dir):
    # Set the path to the directory
    min_epe = float('inf')
    min_epe_file_path = ""

    # Iterate over files in the specified directory
    min_epe_file_name = ""
    for file in os.listdir(action_dir):
        if file.endswith(".pt") and file.startswith("action"):
            # Extract epe value from the filename
            epe_value = float(file.split('_epe_')[1].split('.pt')[0])
            # Check if this epe value is the smallest we've encountered
            if epe_value < min_epe:
                min_epe = epe_value
                min_epe_file_path = os.path.join(action_dir, file)
                min_epe_file_name = file
    print(f"Best EPE file: {min_epe_file_name}")
    return min_epe_file_path, min_epe_file_name, min_epe


def find_rows(csv_path, min_epe):
    # Load the CSV file
    df = pd.read_csv(csv_path)

    # Find the rows where 'eva epe' equals 'min epe' and 'min epe' equals 'min epe'
    result = df[(df['eva epe'] == min_epe) & (df['min epe'] == min_epe)]

    return result


def dir2csv(base_dir):
    # Specify the directory containing the action files
    results = []
    for i in range(2, 11):
        case_id = i
        action_dir = os.path.join(base_dir, f"case_{case_id}")
        file, filename, min_epe = get_best_epe_action(action_dir)
        # print(f"Best EPE file: {filename} with EPE: {min_epe}")
        csv_file = os.path.join(action_dir, f"case_{case_id}.csv")
        res = find_rows(csv_file, min_epe)
        res['case_id'] = case_id
        res.sort_values(by=['eva l2'], inplace=True)
        results.append(res.head(1))
    df = pd.concat(results)
    # print(df)
    selected_df = df[['case_id', 'eva l2', 'eva epe', 'eva pvb']]
    selected_df.columns = ['case_id', 'l2', 'epe', 'pvb']
    output_csv = os.path.join(base_dir, "selected_results.csv")
    selected_df.to_csv(output_csv, index=False)
    print(f"Selected results saved to {output_csv}")

if __name__ == "__main__":
    base_dir = "/Users/guojinc/Downloads/results_epe_0605/outputs_epe"
    dir2csv(base_dir)