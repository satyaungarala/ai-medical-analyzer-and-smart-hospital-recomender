from django.shortcuts import render, redirect
from django.contrib import messages
from django.core.exceptions import ValidationError
from django.conf import settings

from Users.utility.classification import classification_View, predict_with_best_model, load_data, preprocess_data, prepare_data
from .models import userRegisteredTable

import numpy as np
import joblib
import os
from tensorflow.keras.models import load_model


# ================= REGISTER =================
def userRegisterCheck(request):

    if request.method == "POST":

        user = userRegisteredTable(
            name=request.POST.get("name"),
            email=request.POST.get("email"),
            loginid=request.POST.get("loginId"),
            mobile=request.POST.get("mobile"),
            password=request.POST.get("password")
        )

        try:
            user.full_clean()
            user.save()

            messages.success(request,"Registration successful. Wait for admin approval.")
            return render(request,"userRegisterForm.html")

        except ValidationError as ve:
            errors=[]
            for field,msgs in ve.message_dict.items():
                errors += [f"{field}: {m}" for m in msgs]

            return render(request,"userRegisterForm.html",{"messages":errors})

        except Exception as e:
            return render(request,"userRegisterForm.html",{"messages":[str(e)]})

    return render(request,"userRegisterForm.html")


# ================= LOGIN =================
def userLoginCheck(request):

    if request.method=="POST":

        username=request.POST["userUsername"]
        password=request.POST["userPassword"]

        try:
            user=userRegisteredTable.objects.get(
                loginid=username,
                password=password
            )

            if user.status=="Active":

                request.session["id"]=user.id
                request.session["name"]=user.name
                request.session["email"]=user.email

                return redirect("userHome")

            else:
                messages.error(request,"Account not activated.")
                return render(request,"userLoginForm.html")

        except:
            messages.error(request,"Invalid credentials")
            return render(request,"userLoginForm.html")

    return render(request,"userLoginForm.html")


# ================= HOME =================
def userHome(request):

    if not request.session.get("id"):
        return redirect("userLoginForm")

    return render(request,"users/userHome.html")


# ================= TRAINING =================
def training(request):

    if not request.session.get("id"):
        return redirect("userLoginForm")

    # TRAIN ONLY IF MODEL DOESN'T EXIST
    if not os.path.exists("models/RF.pkl"):
        metrics = classification_View()
    else:
        # Load existing models and display their metrics
        metrics = load_existing_model_metrics()

    return render(request,"users/training.html",metrics)

# ================= DATASET VIEW =================
def dataset_view(request):
    """Display dataset preview and information"""
    if not request.session.get("id"):
        return redirect("userLoginForm")

    # Get page number from request, default to 1
    try:
        page = int(request.GET.get('page', 1))
        if page < 1:
            page = 1
    except ValueError:
        page = 1

    dataset_info = get_dataset_preview(page=page)
    return render(request, "users/dataset.html", dataset_info)

def get_dataset_preview(page=1, items_per_page=100):
    """Get a preview of the dataset for display to users with pagination"""
    try:
        file_path = os.path.join('media', 'referrals.csv')
        data = load_data(file_path)

        # Get basic dataset statistics
        total_rows = len(data)

        # Calculate pagination
        total_pages = (total_rows + items_per_page - 1) // items_per_page
        start_idx = (page - 1) * items_per_page
        end_idx = min(start_idx + items_per_page, total_rows)

        # Get paginated data
        paginated_data = data.iloc[start_idx:end_idx]

        dataset_info = {
            "total_rows": total_rows,
            "total_columns": len(data.columns),
            "selected_features": list(data.columns[:10]),  # Show first 10 features
            "target_variable": "selected" if "selected" in data.columns else "N/A",
            "sample_data": paginated_data.values.tolist(),  # Paginated data
            "sample_columns": list(data.columns),  # All column names
            "data_types": dict(data.dtypes.apply(str).head(10)),  # Show data types for first 10 columns
            "missing_values": data.isna().sum().sum(),
            "current_page": page,
            "total_pages": total_pages,
            "items_per_page": items_per_page,
            "showing_from": start_idx + 1,
            "showing_to": end_idx
        }

        return dataset_info

    except Exception as e:
        print(f"Error getting dataset preview: {e}")
        return {
            "error": "Unable to load dataset preview",
            "details": str(e)
        }

def load_existing_model_metrics():
    """Load metrics from existing trained models"""
    import pandas as pd
    from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score, accuracy_score
    import joblib
    import tensorflow as tf
    import numpy as np
    import os

    print("DEBUG: load_existing_model_metrics() called")  # Debug print

    # Load test data to evaluate existing models
    try:
        file_path = os.path.join('media', 'referrals.csv')
        print(f"DEBUG: Loading data from {file_path}")
        data = load_data(file_path)
        data = preprocess_data(data)
        X_train, X_test, y_train, y_test, pipeline = prepare_data(data)

        results = []
        best_model_name = ""
        best_recall = 0

        # List of models to evaluate
        models_to_evaluate = [
            ("KNN", "KNN.pkl"),
            ("LR", "LR.pkl"),
            ("RF", "RF.pkl"),
            ("NB", "NB.pkl"),
            ("XGB", "XGB.pkl"),
            ("ANN", "ANN.h5")
        ]

        for name, filename in models_to_evaluate:
            model_path = f"models/{filename}"
            if os.path.exists(model_path):
                print(f"DEBUG: Evaluating model {name} from {model_path}")
                try:
                    if name == "ANN":
                        model = load_model(model_path)
                        y_pred = (model.predict(X_test) > 0.5).astype(int).flatten()
                        y_prob = model.predict(X_test).flatten()
                    else:
                        model = joblib.load(model_path)
                        y_pred = model.predict(X_test)
                        y_prob = model.predict_proba(X_test)[:,1] if hasattr(model,"predict_proba") else y_pred

                    recall = recall_score(y_test, y_pred)
                    precision = precision_score(y_test, y_pred, zero_division=0)
                    f1 = f1_score(y_test, y_pred, zero_division=0)
                    accuracy = accuracy_score(y_test, y_pred)
                    auc = roc_auc_score(y_test, y_prob)

                    results.append({
                        "Model": name,
                        "Recall": recall,
                        "Precision": precision,
                        "F1": f1,
                        "Accuracy": accuracy,
                        "AUC": auc
                    })

                    if recall > best_recall:
                        best_recall = recall
                        best_model_name = name

                    print(f"DEBUG: Model {name} - Recall: {recall}, Accuracy: {accuracy}")

                except Exception as e:
                    print(f"Error loading model {name}: {e}")
                    continue
            else:
                print(f"DEBUG: Model file not found: {model_path}")

        if not results:
            print("DEBUG: No models were successfully evaluated")
            return {
                "message": "No trained models found or unable to evaluate existing models",
                "error": "No valid model metrics available"
            }

        print(f"DEBUG: Returning results for {len(results)} models")
        return {
            "results_table": results,
            "best_model": best_model_name,
            "best_recall": round(best_recall, 4),
            "dataset_preview": get_dataset_preview()
        }

    except Exception as e:
        print(f"Error loading existing model metrics: {e}")
        import traceback
        traceback.print_exc()
        return {
            "message": "Models trained but unable to load metrics",
            "error": str(e)
        }


# ================= PREDICTION =================
def prediction(request):

    if not request.session.get("id"):
        return redirect("userLoginForm")

    if request.method=="POST":

        try:

            fields = [
                'Age','Referral_Year','Procured_Year',
                'brain_death_True','Mechanism_of_Death_ICH/Stroke',
                'ABO_BloodType_A1','ABO_BloodType_O',
                'approached_True','Eye_Referral_True',
                'referral_to_approach_within_24h'
            ]

            values=[float(request.POST.get(f)) for f in fields]

            # load preprocessing pipeline
            pipeline = joblib.load("models/preprocess.pkl")

            # load best model
            best_model_name="RF"
            model = joblib.load(f"models/{best_model_name}.pkl")

            result = predict_with_best_model(
                best_model_name,
                model,
                pipeline,
                values
            )

            return render(request,"users/prediction.html",{
                "input":dict(zip(fields,values)),
                "pt":result
            })

        except Exception as e:
            print(e)
            return render(request,"users/prediction.html",{
                "error":"Prediction failed"
            })

    return render(request,"users/prediction.html") 