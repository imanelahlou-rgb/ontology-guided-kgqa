# Exact prompts of the GPT-4o baselines

Model gpt-4o, temperature 0.0, one call per question, no example, no correction round.

## B1, direct answer without the knowledge graph

max_tokens = 100

System message:

```text
You answer questions about a COVID-19 dataset of persons, households, tests, contacts and health states. Give only the answer, with no explanation. Formats: for a yes/no question answer Yes or No; for a count give the number only; for a date use YYYY-MM-DD; for several values separate them with ' ; '. If you do not know, give your best guess.
```

User message:

```text
Question: <question>
Answer:
```

Answer parsing: the text is split on ';' and on new lines; a leading 'Answer:' is removed.

## B2, zero-shot text-to-SPARQL

max_tokens = 400

Schema summary: 55 class names and 45 property names (declared or used in the graph; no instances, no domain or range, no examples).

System message:

```text
You translate a question into one SPARQL 1.1 query over an RDF knowledge graph about COVID-19 (persons, households, COVID tests, contacts, health states). Use only the prefixes and the class and property names given. Use ASK for a yes/no question and SELECT (COUNT(DISTINCT ?x) AS ?count) for a count. Return only the query, with no explanation and no code fence.
```

User message (complete):

```text
Prefixes:
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
PREFIX owl: <http://www.w3.org/2002/07/owl#>
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX person: <http://ontology.eil.utoronto.ca/icity/Person/>
PREFIX household: <http://ontology.eil.utoronto.ca/icity/Household/>
PREFIX codo: <https://w3id.org/codo#>
PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>
PREFIX change: <http://ontology.eil.utoronto.ca/icity/Change/>
PREFIX icontact: <http://ontology.eil.utoronto.ca/icontact.owl#>
PREFIX iso21972: <http://ontology.eil.utoronto.ca/ISO21972/iso21972#>
PREFIX time: <http://www.w3.org/2006/time#>
PREFIX schema1: <http://schema.org/>

Classes:
activity:Activity, activity:NonTerminalState, activity:State, activity:TerminalState, codo:COVID19-Vaccine, codo:COVIDRO_AdverseEffect, codo:GeneralBodyStateFinding, codo:LessCommonSymptom, codo:MostCommonSymptom, codo:OtherLessCommonSymptom, codo:RespiratorySymptom, codo:SevereCOVID-19Symptom, codo:SkinManifestation, codo:VaccineShot, covid:BreakThroughInfectionPerson, covid:ContactPerson, covid:ContactWithPositiveCase, covid:CovidDeath, covid:CovidOntologyThing, covid:CovidTest, covid:DateTimeInfection, covid:DurationDescriptionInfection, covid:FirstContactPerson, covid:HealthStateCovid, covid:InfectedState, covid:InfectedStateAsymptomatic, covid:InfectedStateSymptomatic, covid:LastContactPerson, covid:NonInfectedState, covid:OutcomeTest, covid:PersonAtRisk, covid:PersonContactWithEightCases, covid:PersonHealthStateCovid, covid:RecoveredState, covid:RecoveredStateAsymptomatic, covid:RecoveredStateAsymptomaticWithTest, covid:RecoveredStateAsymptomaticWithoutTest, covid:RecoveredStateSymptomatic, covid:RecoveredStateSymptomaticWithTest, covid:RecoveredStateSymptomaticWithoutTest, covid:ResistantPerson, covid:SeniorPerson, covid:SuperSpreader, covid:Symptom, covid:SymptomaticState, covid:VaccinatedPerson, covid:VaccinatedSuperSpreader, covid:Vaccination, person:Person, person:PersonId, person:PersonPD, person:Sex, time:DateTimeInterval, time:DurationDescription, time:Instant

Properties:
activity:beginOf, activity:causes, activity:endOf, change:existsAt, change:manifestationOf, codo:hasSymptom, codo:isVaccinatedWith, codo:vaccinationStatus, covid:CovidOntologyDataProperty, covid:CovidOntologyProperty, covid:hasBeenVaccinated, covid:hasBeginningInfection, covid:hasContact, covid:hasContactWith, covid:hasCovidTest, covid:hasNextState, covid:hasOutcomeTest, covid:hasResult, covid:hasSexLiteral, covid:hasState, covid:isFreeSymptom, covid:startInfection, covid:transmitsCovidTo, household:hasValue, household:isMemberOfHousehold, icontact:hasAddress, icontact:hasBuilding, icontact:hasCity, icontact:hasCountry, icontact:hasPostalCode, icontact:hasStreet, icontact:hasUnitNumber, iso21972:hasNumericalValue, person:hasAge, person:hasPersonID, person:hasSex, person:isLicensedDriver, rdf:type, rdfs:label, schema1:birthDate, time:days, time:hasDurationDescription, time:hasTime, time:inXSDDate, time:inXSDDateTimeStamp

Question: <question>
SPARQL:
```

User message length: 3174 characters.

The generated query is executed once with rdflib on covid_inferred.ttl (the project prefixes are added when missing, as for the framework). No correction round.
