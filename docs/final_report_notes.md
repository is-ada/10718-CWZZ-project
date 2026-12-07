# Notes for the final report (due Dec 8)

## Instructor feedback on the evaluation assignment (Parts 2 and 3)

From the graded CSV (`docs/CWZZ Feedback - evaluation assignment.csv`) and the instructor's later comments:

- **Part 2, field design: write the ideal version.** Assume our model is a real, deployed system and describe how
  it should be tested. That means a live randomized test on a booking site: real travelers, real bookings, real fares.
- **Test the ML system, not the label.** The control group should get the baseline's recommendation (the label on
  the flight with the best on-time history), not "no label". The two groups should differ only in which flight
  gets the label.
- **Make control and treatment unambiguous.** Part 3's design was confusing.
- **Do not show the historical on-time percentage next to our label.** Readers confused it with our predicted
  disruption risk.
- **Answer the open questions.** What "blocks of four" and "groups" mean (the two arms; random assignment that
  keeps them the same size). Why scenarios instead of trips people intend to take. What gives participants a reason
  to care: in the pilot nothing was at stake, so little competed with the label.

## How to handle it in the final report

The instructor said it is fine not to re-run or rebuild everything if there is no time. In that case the report
must state clearly:

1. **The ideal evaluation:** the live booking-site test above.
2. **What we actually did and where it falls short:** a 4-person survey pilot, past trips, no stakes, equal fares,
   on-time % shown, control saw no label.
3. **What we would do with more time:** run the ideal trial, with sample size planned for an effect of about
   1 minute per trip.

The presentation already follows this structure: slide 6 shows the ideal design, and slide 7 compares the pilot
with the ideal.
