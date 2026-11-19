# Field Evaluation Design and Model Revision

**Due:** Thursday, November 19, 11:30pm

You have baselines, ML models, and a model evaluation plan (splits and metrics). This assignment is to connect the model evaluation with the task evaluation. How would we know the model you've developed helps you achieve the goals of your task?

This assignment has three parts:

1. Revise your previous submissions based on feedback from us. Baselines, Models, Model Selection and Metrics.
2. Design the field evaluation (2 pages).
3. Run the field evaluation - as much as you can - and justify why you can't run the full-scale evaluation that you designed.

## Part 1: Revise your previous submissions based on feedback

Go back to your Initial ML Solution and Baselines work and revise it based on feedback. Make sure that you have:

1. **One model metric** (that can be a combination of various component metrics, but you need to specify how you'd combine them to give one number to sort models by) and **one task metric**.
2. A model selection methodology that matches deployment. What are you holding out to generalize to?
3. Explored a large enough ML model space (including hyperparameters).

## Part 2: Field evaluation design (5 points)

Please keep this short (2 pages). Design the randomized controlled experiment you *would* run to find out whether your system works in deployment. Reminder: this is not model evaluation, you already did that with model metrics. This is the use of the model for your task. Here are the components of the design you should answer:

### Design

1. **The causal question:** *"Does [system that we built] improve [outcome] for [population], compared to [what happens today]?"*
2. **Unit of randomization, and why.** Person, cluster/group, etc.
3. **Trial Arms:** How many variations of your system will you test, and what would the variations be? What would be the control arm?
4. **Primary outcome.**
5. **Secondary outcomes.** Are there additional outcomes you also want to measure and report?

### Power calculations

6. **Power.**

   - A **minimum detectable effect** at the sample you can realistically get.
   - A **required sample size** for the effect you actually expect.

   And then, explicitly: *To detect a **X** effect on **[primary outcome]** at 80% power, we need **N** units per arm, which at our rate of **U** units per [day/week/month] is **W** weeks.*

7. **Risks.** What are some risks to the validity of *your* design, and the specific thing what would you do about each?

## Part 3: Run a Pilot Field evaluation (5 points)

Run a pilot version of the design that works end to end (but with a smaller sample size), the smallest version of your design that goes end to end. Report results by taking the design from part 2 and reporting what happened to each of the components (and the results).
