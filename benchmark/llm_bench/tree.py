"""
Author: Guojin Chen @ CUHK-CSE
Homepage: https://gjchen.me
Date: 2024-07-08 09:06:27
LastEditTime: 2024-07-08 17:11:35
Contact: cgjcuhk@gmail.com
Description: getting features from LLM or RL results, using model to predict the results.
"""
import re
import os
import json
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree



def json2feat_df(json_file):
    with open(json_file, 'r') as f:
        data = json.load(f)
    df = pd.json_normalize(data['epe_points'])
    feature_columns = [col for col in df.columns if col.startswith('features.')]
    features_df = df[feature_columns].copy()
    features_df.columns = features_df.columns.str.replace('features.', '')
    # features_df.loc[:, 'K'] = df['result.K']
    features_df[['K', 'case_id', 'epe_id']] = df[['result.K', 'case_id', 'epe_id']]
    return features_df


def get_dataname(base_dir):
    pattern = r'/(.*?)_feature/'
    match = re.search(pattern, base_dir)
    if match:
        dataname = match.group(1)
    else:
        raise ValueError('Dataset name not found.')
    print(f'Dataset name: {dataname}')
    return dataname

def fit_predict(model, model_name, X, y):
    # X = features_df.drop(columns=['K'])
    # y = features_df['K']
    print(f'Fitting {model_name} model')
    X_encoded = pd.get_dummies(X, drop_first=True)
    model.fit(X_encoded, y)
    y_pred = model.predict(X_encoded)
    report = classification_report(y, y_pred, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    return y_pred, report_df

def test_by_case(base_dir):
    dataname = get_dataname(base_dir)
    model_list = {
        'DecisionTree': DecisionTreeClassifier,
        'RandomForest': RandomForestClassifier,
        'XGBoost': XGBClassifier
    }
    for i in range(1, 11):
        json_file = f'{base_dir}/case_{i}/case{i}_info.json'
        features_df = json2feat_df(json_file)
        results_df = features_df.copy()
        X = features_df.drop(columns=['K', 'case_id', 'epe_id'])
        y = features_df['K']
        print(f'Case {i}: {X.shape[0]} samples')
        for model_name, model in model_list.items():
            if model_name == "XGBoost":
                y = y+1
            y_pred, report_df = fit_predict(model(), model_name, X, y)
            if model_name == "XGBoost":
                y_pred = y_pred - 1
            results_df[f'K_{model_name}_pred'] = y_pred
            report_dir = f'./report/{dataname}'
            os.makedirs(report_dir, exist_ok=True)
            report_df.to_csv(f'{report_dir}/case{i}_{model_name}.csv')
            # print(f'{model_name} report: \n{report_df}')
        print(results_df)
        print('\n'*3)

def test_all(base_dir):
    dataname = get_dataname(base_dir)
    model_list = {
        'DecisionTree': DecisionTreeClassifier,
        'RandomForest': RandomForestClassifier,
        'XGBoost': XGBClassifier
    }
    features_df_list = []
    for i in range(1, 11):
        json_file = f'{base_dir}/case_{i}/case{i}_info.json'
        features_df = json2feat_df(json_file)
        features_df_list.append(features_df)
    big_features_df = pd.concat(features_df_list, ignore_index=True)
    big_results_df = big_features_df.copy()
    for model_name, model in model_list.items():
        X = big_features_df.drop(columns=['K', 'case_id', 'epe_id'])
        y = big_features_df['K']
        if model_name == "XGBoost":
            y = y+1
        y_pred, report_all = fit_predict(model(), model_name, X, y)
        if model_name == "XGBoost":
            y_pred = y_pred - 1
        big_results_df[f'K_{model_name}_pred'] = y_pred
        # print(f"predict: {y_pred}")
        report_dir = f'./report/{dataname}'
        os.makedirs(report_dir, exist_ok=True)
        report_all.to_csv(f'{report_dir}/all_{model_name}.csv')
        # print(f'{model_name} report: \n{report_all}')
        # print('\n'*3)
    print(big_results_df)



if __name__ == '__main__':
    # base_dir = './iccad13_feature/dppo'
    # test_by_case(base_dir)
    # test_all(base_dir)

    base_dir = './nvdla_feature/dppo'
    test_by_case(base_dir)
    test_all(base_dir)