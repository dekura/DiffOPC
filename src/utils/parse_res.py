import re
import csv

def parse_openilt_export_to_csv(input_filepath, output_filepath):
    # Define a regex pattern to match and extract relevant data
    pattern = r"\[Testcase (\d+)\]: L2 (\d+); PVBand (\d+); EPE (\d+); Shot: (\d+); SolveTime: (\d+\.\d+)s"

    # Initialize a list to hold all the parsed data
    data = []

    # Open the input file and process each line
    with open(input_filepath, 'r') as file:
        for line in file:
            match = re.match(pattern, line.strip())
            if match:
                case = f"case{match.group(1)}"
                l2 = match.group(2)
                pvb = match.group(3)
                epe = match.group(4)
                shot = match.group(5)
                solve_time = match.group(6)  # You can also export solve time if needed
                data.append([case, l2, pvb, epe, shot])

    # Open the output CSV file and write the data
    with open(output_filepath, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        # Write the header
        writer.writerow(['case', 'l2', 'pvb', 'epe', 'shot'])
        # Write the data rows
        writer.writerows(data)




def parse_diffopc_to_csv(input_filepath, output_filepath):
    # Define a regex pattern to match and extract the relevant data
    pattern = r"\[([\d-]+\s[\d:,]+)\].*\[INFO\] - \[Testcase (\d+)\]: L2 (\d+); PVBand (\d+); EPE (\d+); Shot: (-?\d+); BestIter: (\d+) SolveTime: (\d+\.\d+)s"

    # Initialize a list to hold all the parsed data
    data = []

    # Open the input file and process each line
    with open(input_filepath, 'r') as file:
        for line in file:
            match = re.search(pattern, line)
            if match:
                timestamp = match.group(1)
                case = f"case{match.group(2)}"
                l2 = match.group(3)
                pvband = match.group(4)
                epe = match.group(5)
                shot = match.group(6)
                best_iter = match.group(7)
                solve_time = match.group(8)
                data.append([timestamp, case, l2, pvband, epe, shot, best_iter, solve_time])

    # Open the output CSV file and write the data
    with open(output_filepath, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        # Write the header
        writer.writerow(['timestamp', 'case', 'l2', 'pvband', 'epe', 'shot', 'best_iter', 'solve_time'])
        # Write the data rows
        writer.writerows(data)



if __name__ == '__main__':
    # # OpenILT Usage example
    # input_txt = '/Users/guojinc/Downloads/openilt_simpleilt_nvdla.txt'
    # output_csv = '/Users/guojinc/Downloads/openilt_simpleilt_nvdla.csv'
    # parse_openilt_export_to_csv(input_txt, output_csv)

    # Usage example
    input_txt = '/Users/guojinc/Downloads/diffopc_no_sraf.txt'
    output_csv = '/Users/guojinc/Downloads/diffopc_no_sraf.csv'
    parse_diffopc_to_csv(input_txt, output_csv)

