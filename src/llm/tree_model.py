"""
Author: Guojin Chen @ CUHK-CSE
Homepage: https://gjchen.me
Date: 2024-07-08 09:06:27
LastEditTime: 2024-07-14 16:45:46
Contact: cgjcuhk@gmail.com
Description: getting features from LLM or RL results, using model to predict the results.
"""
import re
import os
import json
import torch
import pickle
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from src.llm.utils import get_best_epe_action, get_vertices_by_action, vertices_to_edges



def json2feat_df(json_file):
    with open(json_file, 'r') as f:
        data = json.load(f)
    df = pd.json_normalize(data['epe_points'])
    feature_columns = [col for col in df.columns if col.startswith('features.')]
    features_df = df[feature_columns].copy()
    features_df.columns = features_df.columns.str.replace('features.', '')
    features_df[['Y', 'K', 'D', 'case_id', 'epe_id', 'mp_velocity']] = df[['result.Y', 'result.K', 'result.D', 'case_id', 'epe_id', 'location.mp_velocity']]
    return features_df


def get_dataname(base_dir):
    pattern = r'\./(.*?)_feature/'
    match = re.search(pattern, base_dir)
    if match:
        dataname = match.group(1)
    else:
        raise ValueError('Dataset name not found.')
    return dataname


def list_case_folders(directory):
    case_folders = [folder for folder in os.listdir(directory) if os.path.isdir(os.path.join(directory, folder)) and folder.startswith('case_')]
    return case_folders

class TreeBuilder:
    def __init__(
                self,
                dataset_name,
                features_dir,
                y_cond='5yeqkd',
                rl_results_dir='./rl_results',
                save_report=False):
        self.features_dir = features_dir
        self.dataname = dataset_name
        self.model_list = {
            'DecisionTree': DecisionTreeClassifier,
            'RandomForest': RandomForestClassifier,
        }
        self.y_cond = y_cond
        self.case_folders = list_case_folders(features_dir)
        self.total_cases = len(self.case_folders)
        self.save_report = save_report
        self.report_dir = f'./report/report_{y_cond}/{self.dataname}'
        self.rl_results_dir = rl_results_dir
        pattern = r"^\d+"
        match = re.match(pattern, y_cond)
        if match:
            y_class = int(match.group(0))
            self.y_class = y_class
        else:
            raise ValueError('Y condition not found.')


    def get_case_features(self, case_id):
        json_file = f'{self.features_dir}/case_{case_id}/case{case_id}_info.json'
        features_df = json2feat_df(json_file)
        results_df = features_df.copy()
        X = features_df.drop(columns=['Y', 'K', 'D', 'case_id', 'epe_id', 'mp_velocity'])
        y = features_df['Y']
        if self.y_cond == 'yeqk':
            y = y + 1
            raise ValueError('Not implemented for yeqk yet.')
        return X, y, results_df

    def get_all_features(self):
        all_X = []
        all_y = []
        all_res = []
        for i in range(1, self.total_cases + 1):
            X, y, results_df = self.get_case_features(i)
            all_X.append(X)
            all_y.append(y)
            all_res.append(results_df)
        all_X = pd.concat(all_X, ignore_index=True)
        all_y = pd.concat(all_y, ignore_index=True)
        all_res = pd.concat(all_res, ignore_index=True)
        return all_X, all_y, all_res

    def fit_predict(self, model, model_name, X, y):
        # print(f'Fitting {model_name} model')
        X_encoded = pd.get_dummies(X, drop_first=True)
        model.fit(X_encoded, y)
        y_pred = model.predict(X_encoded)
        report = classification_report(y, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        return y_pred, report_df

    def test_by_case(self, case_id):
        X, y, res_df = self.get_case_features(case_id)
        # print(f'Case {case_id}:')
        for model_name, model in self.model_list.items():
            y_pred, report_df = self.fit_predict(model(), model_name, X, y)
            res_df[f'Y_{model_name}_pred'] = y_pred
            if self.save_report:
                os.makedirs(self.report_dir, exist_ok=True)
                report_df.to_csv(f'{self.report_dir}/case{case_id}_{model_name}.csv')
            # print(f'{model_name} on case {case_id} report: \n{report_df}')
        # print('\n'*3)
        return res_df, report_df

    def get_case_opt_edge_params(self, case_id):
        base_dir = self.rl_results_dir
        base_path = f'{base_dir}/case_{case_id}'
        metadata_path = f'{base_path}/metadata_initial.pkl'
        action_path, action_name, action_epe = get_best_epe_action(base_path)
        action = torch.load(action_path, map_location='cpu')
        metadata = pickle.load(open(metadata_path, 'rb'))
        action_mask = metadata['action_mask']
        # init_edge_params = vertices_to_edges(metadata['original_vertices'], metadata['polygon_ids'])
        # original_measure_points = metadata['epe_points'].clone()
        opt_vertices, opt_measure_points = get_vertices_by_action(action, action_mask, metadata)
        opt_edge_params = vertices_to_edges(opt_vertices, metadata['polygon_ids'])
        return opt_edge_params

    def test_all(self):
        self.all_X, self.all_y, all_res = self.get_all_features()
        for model_name, model in self.model_list.items():
            y_pred, report_all = self.fit_predict(model(), model_name, self.all_X, self.all_y)
            all_res[f'Y_{model_name}_pred'] = y_pred
            if self.save_report:
                os.makedirs(self.report_dir, exist_ok=True)
                report_all.to_csv(f'{self.report_dir}/all_{model_name}.csv')
            print(f'{model_name} on all cases report: \n{report_all}')
        return all_res

    def revertY2dis(self, pred_Y):
        y_class = self.y_class
        if y_class == 3:
            # min -1
            return pred_Y * 10
        elif y_class == 5:
            # min -2
            return pred_Y * 8
        elif y_class == 7:
            # min -3
            return pred_Y * 6
        elif y_class == 9:
            # min -4
            return pred_Y * 4
        else:
            raise ValueError(f'Y class = {y_class} not found.')



if __name__ == '__main__':
    # base_dir = './iccad13_feature/dppo'
    # test_by_case(base_dir)
    # test_all(base_dir)

    # base_dir = './nvdla_feature/dppo'
    # test_by_case(base_dir)
    # test_all(base_dir)
    for c in ['3', '5', '7', '9']:
        y_cond = f'{c}yeqkd'
        for dataset_name in ['iccad13', 'nvdla']:
            print(f'Testing {dataset_name} with {y_cond}')
            tree = TreeBuilder(dataset_name, f'./{dataset_name}_feature/dppo_feature_by_llm_{y_cond}', y_cond=y_cond, save_report=False)
            tree.test_all()
            for i in range(1, tree.total_cases + 1):
                tree.test_by_case(i)

    #     tree = TreeBuilder('iccad13', './iccad13_feature/dppo_feature_by_llm_3yeqkd', save_report=True)
    #     tree.test_all()
    #     for i in range(1, 11):
    #         tree.test_by_case(i)

    # tree = TreeBuilder('nvdla', './nvdla_feature/dppo/feature_by_llm', save_report=True)
    # tree.test_all()
    # for i in range(1, tree.total_cases + 1):
    #     tree.test_by_case(i)