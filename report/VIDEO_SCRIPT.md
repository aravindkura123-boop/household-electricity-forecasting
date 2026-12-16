# Milestone 4 video script (about 12 minutes)

Record the screen with your voice. Upload as **Unlisted** and paste the link into the first page of the report.
Before recording: open the slides, the Colab notebook, a terminal in the repo folder, and the folder `tests/unseen/`.

## 0:00 Introduction (1 min)
*Show: title slide.*
"Hi, I'm Aravind Kura, student ID A00095460. My project forecasts how much electricity a home will use 1, 6 and 24 hours from now, using the last week of its meter readings. I'll show the data and model, then start the app and use it live, including a case where it fails."

## 1:00 Problem and data (2 min)
*Show: notebook section 1 and its plots.*
"The data is the UCI household power dataset: about two million one-minute readings from one house in France, 2006 to 2010, licence CC BY 4.0. I average it to hours. You can see the morning and evening peaks here, and that winter is higher. About 1.25% of minutes are missing; I fill a missing hour with the same hour a week earlier, so I never use future data."

## 3:00 Split and model (2.5 min)
*Show: notebook sections 3 to 7.*
"Because this is a time series I split by date: first 70% to train, next 15% to validate, last 15% to test. A random split would leak the future. The scaler is fitted on training data only. The model is one LSTM layer and one linear layer that predicts all three horizons. I tried three configurations; they are very close, and the smallest one, 32 units, had the best validation error."

## 5:30 Results (2 min)
*Show: results table in the M4 report.*
"On the test period, which the model never saw, the error is 0.34 kilowatts at one hour and 0.41 at six and twenty-four hours. It beats all three simple rules at every horizon, by 12 to 18 percent against the best one. The 80% ranges actually covered about 85% of outcomes."

## 7:30 Live app (2.5 min)
*Show: terminal. Type `python app.py`, open http://localhost:5000.*
"I'll start it from the repo. It runs on the CPU with no notebook and no internet."
*Click Run a forecast, click the first sample week.*
"This is a real week. The line is the last seven days, the three dots are the forecasts, and the bars are the 80% ranges. A prediction takes about two milliseconds."
*Run `python -m pytest -q`.*
"The tests include parity: the app gives the same numbers as the Colab notebook."

## 10:00 Unseen input and a failure (1.5 min)
*Upload `tests/unseen/unseen_night_ev_charging.csv`.*
"This week is not from the dataset. I wrote it: a home that charges an electric car at 7.2 kilowatts every night from midnight to five. The week ends at 11 pm, so the next hour should be about 7 kilowatts. The model says about 0.5. That is a real failure, and the reason is that nothing like overnight car charging exists in the training data. It learned one house from 2006 to 2010."
*Upload any .txt file or a wrong CSV.*
"And if the input is invalid, it says what is wrong and keeps running."

## 11:30 Close (30 s)
"So: a small LSTM beats the simple rules and runs easily on a laptop, but it is specific to the home it learned from. Next I would add weather and test on other households. Thanks for watching."
