import argilla as rg
from argilla._models import Role
from typing import Literal, List
import pandas as pd
import numpy as np



class DataAnnotationFramework:

    def __init__(self, argilla_url: str, api_key: str):
        self.client = rg.Argilla(api_key=api_key, api_url=argilla_url)

    def define_workspace(self,workspace_name:str):
        if self.get_workspace(workspace_name)!=None:
            print(f"Workspace {workspace_name} already exists")
            return self.get_workspace(workspace_name)
        return rg.Workspace(workspace_name,client=self.client).create()
        
    def get_workspaces(self):
        return self.client.workspaces
    
    def get_workspace(self,workspace_name:str):
        return self.client.workspaces(workspace_name)
    
    def delete_workspace(self,workspace_name:str):
        self.get_workspace(workspace_name).delete()
        
    def get_users(self,workspace_name:str):
        return self.client.workspaces(workspace_name).users()
    
    def get_dataset(self,dataset_name:str):
        dataset = self.client.datasets(name=dataset_name)
        return dataset
    
    def add_user(self,workspace_name:str,username:str,first_name:str,last_name:str,password:str,role:Literal[Role.annotator,Role.admin,Role.owner]=Role.annotator):
        # print(self.client.users(username))
        if self.client.users(username)==None:
            user=rg.User(username=username,first_name=first_name,last_name=last_name,password=password,role=role)
            user.create()
            user.add_to_workspace(self.client.workspaces(workspace_name))
        else:
            print(f"User {username} already exists")
            retrieved_user = self.client.users(username)
            try: 
                retrieved_user.add_to_workspace(self.client.workspaces(workspace_name))
            except Exception as e:
                print(f"User {username} is already in workspace {workspace_name}")

    def create_dataset(self, data: pd.DataFrame, dataset_name: str, workspace_name: str,
                   guidelines: str, minimum_annotation_per_record: int = 1):

        def _as_text(value) -> str:
            if pd.isna(value):
                return ""
            return str(value)

        def _as_yes_no(value) -> str:
            if pd.isna(value):
                return "NO"
            normalized = str(value).strip().upper()
            return "YES" if normalized == "YES" else "NO"



        # --- Define fields ---
        fields = [
            rg.TextField(name="Original Sentence"),
            rg.TextField(name="Original Sentence Label"),
            rg.TextField(name="Transformed Sentence"),
            rg.TextField(name="Transformation Type Definition"),
            
        ]

        questions = [
            rg.LabelQuestion(
                name="transformation_correct",
                labels={"YES": "Yes", "NO": "No"}, # or ["YES", "NO"]
                title="Is the transformation correct?",                   
                description="Select whether the applied transformation is correct.",                    
                required=True,                   
            ),
            rg.LabelQuestion(
                name="meaning_preserved",
                labels={"YES": "Yes", "NO": "No"}, # or ["YES", "NO"]
                title="Is the meaning preserved?",                   
                description="Select whether the applied transformation preserves the original meaning.",                    
                required=True,                   
            ),
            rg.LabelQuestion(
                name="label_preserved",
                labels={"YES": "Yes", "NO": "No"}, # or ["YES", "NO"]
                title="Is the label preserved?",                   
                description="Select whether the applied transformation preserves the original label or not.",                    
                required=True,                   
            ),
            rg.LabelQuestion(
                name="transformability",
                labels={"YES": "Yes", "NO": "No"}, # or ["YES", "NO"]
                title="Is this sentence transformable under the required transformation type and directionality?",                   
                description="Select whether this sentence can undergo the required transformation type while respecting the directionality constraints (e.g., preserving or flipping the target attribute) and still produce valid output.",                    
                required=True,                   
            ),
            rg.TextField(name="transformability_reason", title="Reason for transformability judgment", description="Provide a brief explanation for your judgment on transformability, especially if you marked it as NO. This helps clarify the specific constraints or issues that influenced your decision."),
            rg.TextField(name="transformation_correctness_judge_reason", title="Reason for transformation correctness judgment", description="Provide a brief explanation for your judgment on transformation correctness, especially if you marked it as NO. This helps clarify the specific issues or errors that influenced your decision."),
        ]

        settings = rg.Settings(
            fields=fields,
            guidelines=guidelines,
            questions=questions,
            distribution=rg.TaskDistribution(min_submitted=minimum_annotation_per_record)
        )

        dataset = rg.Dataset(
            name=dataset_name,
            workspace=workspace_name,
            settings=settings,
            client=self.client
        ).create()

        # --- Required columns ---
        required_cols = ["original_sentence", 
            "original_sentence_label",
            "transformed_sentence",
            "transformation_type",
            "meaning_preserved",
            "label_preserved",
            "transformation_correct",
            "transformable",
            "transformability_reason",
            "transformation_correctness_judge_reason"
        ]
         
        for col in required_cols:
            if col not in data.columns:
                raise ValueError(f"DataFrame must contain '{col}' column")

        # --- Build records ---
        records = []
        for _, row in data.iterrows():
            original_sentence = _as_text(row["original_sentence"])
            original_sentence_label = _as_text(row["original_sentence_label"])
            transformed_sentence = _as_text(row["transformed_sentence"])
            transformation_type = _as_text(row["transformation_type"])
            meaning_preserved = _as_yes_no(row["meaning_preserved"])
            label_preserved = _as_yes_no(row["label_preserved"])
            transformation_correct = _as_yes_no(row["transformation_correct"])
            transformability = _as_yes_no(row["transformable"])
            transformability_reason = _as_text(row["transformability_reason"])
            transformation_correctness_judge_reason = _as_text(row["transformation_correctness_judge_reason"])


            # Build record
            records.append(
                rg.Record(
                    fields={
                        "Original Sentence": original_sentence,
                        "Original Sentence Label": original_sentence_label,
                        "Transformed Sentence": transformed_sentence,
                        "Transformation Type Definition": transformation_type
                    },
                    suggestions=[
                        rg.Suggestion(question_name="transformation_correct", value=transformation_correct, type="model"),
                        rg.Suggestion(question_name="meaning_preserved", value=meaning_preserved, type="model"),
                        rg.Suggestion(question_name="label_preserved", value=label_preserved, type="model"),
                        rg.Suggestion(question_name="transformability", value=transformability, type="model"),
                        rg.Suggestion(question_name="transformability_reason", value=transformability_reason, type="model"),
                        rg.Suggestion(question_name="transformation_correctness_judge_reason", value=transformation_correctness_judge_reason, type="model")

                    ],
                    
                )
            )

        dataset.records.log(records=records)
        print(f"{len(records)} records logged in dataset '{dataset_name}'.")
    
    def change_min_annotations(self,dataset_name:str,minimun_annotation_per_record:int=1):
        
        dataset=self.client.datasets(dataset_name)
        dataset.settings.distribution.min_submitted=minimun_annotation_per_record
        dataset.update()
    
    def trace_annotation_progress(self,dataset_name:str,with_user_details:bool=False):
        dataset=self.client.datasets(dataset_name)
        return dataset.progress(with_users_distribution=with_user_details)
    
    def export_dataset_to_hub(self,dataset_name:str,repo_id:str,token:str):
        dataset:rg.Dataset=self.client.datasets(dataset_name)
        dataset.to_hub(repo_id=repo_id,token=token)
    
    def local_backup(self,dataset_name:str,output_path:str):
        dataset:rg.Dataset=self.client.datasets(dataset_name)
        dataset.to_disk(output_path)
    
    def load_from_local_backup(self,input_path:str):
        dataset:rg.Dataset=rg.Dataset.from_disk(input_path,client=self.client)
        return dataset

