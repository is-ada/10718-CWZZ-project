Course website: https://dssg.github.io/MLinPractice/project/

Project Scope and Proposal Worksheet
10-718  ·  one sheet per team  · Make sure to work on it together.  You can add more lines for an answer but please don’t exceed 5 pages total.

Team: ______________CWZZ________________          Project: ____Weather-Aware Flight Delay Prediction____


Team Members: __Ada Chen, Frank Wu, Oliver Zhang, Tianjie Zhang__
1.  THE PROBLEM — what problem are you solving, how big is it, and for whom? How many people or organizations does it affect?
Who has this problem today, and what do they do about it right now? Name a person or a role, not a category.
Our users are people planning to book a flight and passengers who have already booked. They need to know how likely a flight is to be cancelled and how seriously it might be delayed. This information is especially useful when arranging connecting flights, appointments, accommodation, or ground transportation.
Travelers currently rely on airline status updates and weather information to judge disruption risk. Our project will provide flight-specific probability estimates for both trip planning and the day of travel.
The initial coverage will include domestic flights involving 20 - 30 major U.S. airports. We will measure the scope by the number of scheduled flights covered each year.


2.  THE GOAL — what outcome are you trying to change? Be specific, concrete, and measurable. Refer back to the scoping guide and class discussions.
We are trying to change ______, measured by ______.  It must be measurable by someone other than you.
Our goal is to provide accurate, well-calibrated predictions of each flight’s cancellation probability and arrival-delay severity.
We will measure success using probability prediction error and calibration on unseen flights. For example, among flights assigned a 20% cancellation probability, approximately 20% should actually be cancelled.


3.  THE ACTION — what happens when your system produces an output? Who acts on it? How often? What do they do with the output?
When the system flags or recommends something, WHO does WHAT?  Be specific here.
A traveler enters a flight number and date, or its airline, route, and scheduled departure time. The system returns cancellation and arrival-delay probabilities.
The traveler reads the report as a reference for travel planning (whether to book this flight). They can also request an updated estimate before departure to plan on their arrangement.



4.  CAPACITY — how many can they do?
State a number for capacity and justify it. This number determines your metric. If you cannot name it, you may not have scoped the project well. Your project may not have a capacity constraint, but that is unlikely. If you decide it does not apply to you, be very thorough about why.
They can act on ______one flight’s risk report__________  per  _______query_______ .




5.  THE DATA — what will you use, and do you have it now?
What is/are the data source(s). Have it today / can get it by ______ .  What is your fallback if you cannot?
We will use 2016-2025 BTS Reporting Carrier On-Time Performance records, together with the latest available 2026 records for additional testing. Relevant fields include airline, route, date, scheduled times, arrival-delay minutes, cancellation status, and diversion status.
We will join these records with NOAA Local Climatological Data Version 2 weather observations at the origin and destination airports. Candidate features include precipitation, wind, visibility, temperature, and cloud ceiling.
Booking-time predictions will use scheduled flight details and historical patterns. Travel-day predictions will additionally use weather available two hours before scheduled departure.
The public sources have been identified. Downloading, validating, and joining the initial dataset are planned for the first two project weeks. The fallback is to use five years of data or fewer airports. A schedule-and-history model will provide a working version while weather coverage is expanded.


6.  THE ML ANALYSIS — describe / detect / predict / change behavior / generate?
Given the goal, action and data — which do you actually need? Circle one or more, and say why the others do not fit.
Predict. We will estimate the probabilities of future flight outcomes.
A binary model will predict cancellation probability. A second model will predict arrival-delay severity for completed flights using three categories:
On time or slightly late: less than 15 minutes late, including early arrival.
Moderate delay: 15–59 minutes late.
Major delay: at least 60 minutes late.
The three delay probabilities will sum to 100% and will be presented as conditional on flight completion. Training labels will come from cancellation status and recorded arrival-delay minutes.
Our main approach will use gradient-boosted trees with flight details, historical reliability features, and weather. Descriptive analysis will support feature design and help identify seasonal patterns.





Evaluation, baseline, and the non-ML version
7.  HOW WOULD YOU KNOW IT WORKED?
How would you know the model worked? And beyond the model — what would you observe in the world 3/6/9/12 months after launch? Who would you test with, and how many?
The main metrics will be Brier scores for cancellation and delay-category probabilities. We will also measure calibration and PR-AUC for cancellation and major delays.
After launch, we will save predictions before departure and match them with confirmed outcomes as those become available. At six months, we will assess forecast accuracy, calibration, query coverage, and response time using these logged predictions. We will test with general users of our service and in distribution flights happening after our launch.


8.  THE NON-ML VERSION
What is the simplest rule, sort, filter, checklist, or current practice that partly solves this? What does ML add over it?
The simplest version is a flight-status and weather checklist. It displays the airline’s published status and official weather alerts for the departure and arrival airports. Fixed rules highlight flights with an announced disruption or an active severe-weather warning.
This provides a coarse indication of risk. ML adds flight-specific cancellation probabilities and estimates of delay severity by combining schedules, historical patterns, and weather conditions.


9.  A SIMPLE ML BASELINE — WHAT IS IT, AND BY HOW MUCH SHOULD YOU BEAT IT?
What simple ML model could you use as an additional baseline? How much better than it do you need to be for this to be worth deploying?
Our simple ML baseline will be a zero-shot LLM.
A fixed prompt will provide the flight’s airline, route, scheduled times, historical summary features, and available weather information. The LLM will return a structured cancellation probability and three conditional arrival-delay probabilities.
We will evaluate the LLM and gradient-boosted models on the same flights with the same available input information. Our initial target is at least a 10% relative reduction in Brier score for each prediction task compared with the LLM baseline. We will also compare calibration, inference cost, and response time.


10.  BIGGEST RISK
In one or two sentences: what is most likely to make this fail? Use the failure modes from week 1.
The biggest risk is that historical flight patterns and known weather provide insufficient information about operational disruptions, producing unreliable flight-specific probabilities. We will address this through recent-flight evaluation, calibration checks, and direct measurement of the additional predictive value of travel-day weather.


Note:

1. Goal to be higher-level: improve experience of passengers - a discussion needed for connection between accurate prediction and good passengers experience.

2. Ethical perspective: more small airports or rural areas to be concerned later.

3. Non-ML baseline: select some features to do ranking or basic algorithm. E.g., avg delay time for the same flight in the past month, airline, etc.

4. Before flight, also considering the info about previous flight for prediction.