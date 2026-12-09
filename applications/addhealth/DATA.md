# Add Health data: access and required file

**The data cannot be shared.** This application uses the restricted-use data of the National
Longitudinal Study of Adolescent to Adult Health (Add Health), released under a data use
agreement with the Carolina Population Center. This repository contains no Add Health record.
`results/addhealth` holds aggregate results only.

## How to apply

Researchers apply for a restricted-use contract at <https://addhealth.cpc.unc.edu/data/>. The
friendship nominations are part of the restricted-use data. The public-use sample does not
contain them.

## The file the code expects

Full mode reads one CSV file, by default `data/addhealth/Add_health_risky.csv` (the folder is
git-ignored). One row is one student of the Wave I in-home survey. The columns that are used:

| Column | Content |
|---|---|
| `aid` | student identifier |
| `scid` | school identifier (the group) |
| `risky` | outcome, 0/1: the student engages in risky behavior |
| `intelligence` | self-rated intelligence on the scale 1 to 6; the code builds the dummies "3 to 4" and "5 to 6" |
| `white` | 0/1 |
| `female` | 0/1; the value 8 marks a missing answer and the row is dropped |
| `logincome` | log of family income |
| `age` | age in years |
| `gpa` | grade point average |
| `mf1aid` ... `mf5aid` | identifiers of up to five male friends named by the student |
| `ff1aid` ... `ff5aid` | identifiers of up to five female friends named by the student |

**Limit.** The script that built this extract from the in-home respondents is not available.
The table states what the estimation code needs. It does not document how the outcome `risky`
and the sample were constructed from the original Add Health variables.

## How the sample and the network are built (`classo/empirical_core.py`, `load_empirical_data`)

1. Rows with a missing answer for `female` are dropped.
2. Schools with fewer than 10 students are dropped.
3. Within each school, `F_ij = 1` if student `i` names student `j` in one of the ten nomination
   columns and `j` is in the sample in the same school. Nominations of students outside the
   sample or in another school give no link. The peer average of a student without links is
   zero.
4. The first step (NPL) is run school by school. A school whose average first-step peer term is
   at most 0.001 or at least 0.999 is dropped. These are schools in which no student names a
   friend in the sample.
5. The analysis sample has 119 schools and 9,262 students.

## Running the full mode

Run it on the machine that is allowed to hold the data.

```
python applications/addhealth/pipeline.py full --data <path to the CSV> --run runs/addhealth --workers 32
```

The steps can also be run one by one (see the docstring of `pipeline.py`). The run folder
contains school-level records. It must stay on that machine. The last step, `export`, writes the
aggregate files that may be copied, and stops with an error if one of its checks fails.

| Step | Run time (one core) |
|---|---|
| `main` (estimates, IC for K = 1..4, APEs, two bootstraps with B = 1000) | about 25 minutes |
| `observed` | about 5 minutes |
| `draws`, 1,000 draws | about 170 seconds per draw, 47 CPU-hours in total |
| `robust` | several CPU-hours |

**Male and female friends.** `applications/addhealth/peer_types.py` estimates the model with one
peer effect for the friends named in the columns `mf1aid` ... `mf5aid` and one for the friends
named in `ff1aid` ... `ff5aid`, with the sample and the settings of `main`. Its steps are
`prepare`, `check`, `observed`, `bias` and `export` (or `full`); see its docstring. The export
follows the rules below. Its aggregates are stored in `results/addhealth/types`, and Section 7
of the notebook shows them. The steps take about 10 minutes with 20 cores.

## What is exported and what is not

`export_aggregates.py` copies named fields only. Exported: estimates, APEs and bootstrap draws
of the estimators for the homogeneous model and for the partition with two clusters, the IC
values, the test statistics of every bootstrap draw, network statistics (means and shares), and
the selected number of clusters in the robustness checks.

Not exported:

- records of students or schools (identifiers, the partition, school effects, CCPs);
- statistics of a group of fewer than 20 schools, which excludes the clusters of the partitions
  with three and four clusters;
- minima and maxima of school sizes and degrees, and quantities computed from them;
- counts of dropped students or schools, the size of the extract, and the sample sizes of the
  robustness checks on subsamples;
- the checksum of the data file, and the commands and diagnostics of the runs.
