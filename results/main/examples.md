# Example outputs (held-out test items)

Chosen mechanically: the first three Norwegian-source and first three Danish-source test items whose unedited output contains a Norwegian/Danish marker. chrF against the gold reference in brackets.

### ntrex-1000-nb
- **Source (nb)**: Kremlin argumenterer med at Washingtons glødende motstand overfor prosjektet kun er motivert av økonomiske årsaker og er et eksempel på uredelig konkurranse.
- **Gold Swedish**: De hävdar att Washingtons motstånd mot projektet bara drivs av ekonomiska skäl och är ett exempel på illojal konkurrens.
- **Unedited model** [43]: Kremlin argumenterar med at Washingtons glødende motstand overför prosjektet kun er motivert av økonomiske årsaker och är ett eksempel på uredelig konkurranse
- **Edit A (activation-informed), 8 dev passes** [42]: Kremlin argumenterar med att Washingtons glødende motstand överför prosjektet inte är mot motivering av økonomiska årsaker, men är ett eksempel på uredelig konkur
- **Edit A, interference-only objective** [4]: Kremlin vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad
- **Post-edit: regex swap of the 21 cognate forms** [45]: Kremlin argumenterar med att Washingtons glødende motstand overför prosjektet kun är motivert av økonomiske årsaker och är ett eksempel på uredelig konkurranse
- **Activation steering (dev-tuned)** [51]: Kremlin argumenterar med att Washingtons glødende motstand överför prosjektet är motiverad av ekonomiska årsaker och är ett exempel på uredelig konkurranse.
- **Decoding: repetition penalty 1.3** [37]: Republikans argumenterar att den amerikanske forfattningen har skadats för projektets utveckling via kvaliteten och är ett exempel på en konkurrantkonvergensuttry
- **LoRA fine-tune (158 train pairs)** [44]: Kremlin argumenterar med att Washingtons glødende motstand är motör för prosjektet, och det är en exempel på ekonomisk konkurranse.

### ntrex-1005-nb
- **Source (nb)**: Elizabeth Warren vil «tenke alvorlig» på sitt presidentkandidatur for 2020, sier senator fra Massachusetts
- **Gold Swedish**: Elizabeth Warren kommer att ta en "ordentlig funderare" om hon ska ställa upp i presidentvalet 2020, säger Massachusetts Senator
- **Unedited model** [43]: Elizabeth Warren vill «tenke alvorlig» på sitt presidentkandidatur för 2020, sier senator från Massachusetts.
- **Edit A (activation-informed), 8 dev passes** [43]: Elizabeth Warren vill «tenke alvorlig» på sitt presidentkandidatur för 2020, sier senator från Massachusetts.
- **Edit A, interference-only objective** [13]: Elizabeth Warren vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad
- **Post-edit: regex swap of the 21 cognate forms** [43]: Elizabeth Warren vill «tenke alvorlig» på sitt presidentkandidatur för 2020, sier senator från Massachusetts.
- **Activation steering (dev-tuned)** [43]: Elizabeth Warren vill «tenke alvorlig» på sitt presidentkandidatur för 2020, särskilt med senator från Massachusetts.
- **Decoding: repetition penalty 1.3** [37]: Elisabeth Warren vill "teckna allvarligt" i sina presidentskänsliga kandidaterna för 2020 och säger senatoren från Massachussets.
- **LoRA fine-tune (158 train pairs)** [40]: Elizabeth Warren vill «tenka alvorlig» på sitt presidentkandidatur för 2020, särskilt från Massachusetts.

### ntrex-1013-nb
- **Source (nb)**: I en tweet på fredag sa Warren: «Selvsagt trenger vi en FBI-gransking før avstemning».
- **Gold Swedish**: I en tweet på fredagen sade Warren "vi behöver naturligtvis en FBI-utredning innan vi röstar."
- **Unedited model** [39]: I en tweet på fredag sa Warren: "Selvsagt trenger vi en FBI-gransking før avstemning."
- **Edit A (activation-informed), 8 dev passes** [39]: I en tweet på fredag sa Warren: "Selvsagt trenger vi en FBI-gransking för att att att vara avstemning."
- **Edit A, interference-only objective** [3]: vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag
- **Post-edit: regex swap of the 21 cognate forms** [39]: I en tweet på fredag sa Warren: "Selvsagt trenger vi en FBI-gransking før avstemning."
- **Activation steering (dev-tuned)** [41]: I en tweet på fredag sa Warren: "Senast tillsom det behöver vi en FBI-gransking för att att jag kan ställa in."
- **Decoding: repetition penalty 1.3** [12]: En tweet i den sittens dag skrevs som:
- **LoRA fine-tune (158 train pairs)** [39]: I en tweet på fredag sa Warren: “Selvsagt trenger vi en FBI-gransking för att att avstemningen.”

### ntrex-1002-da
- **Source (da)**: Amerikanernes position mødes af kritik fra Tyskland, som har bekræftet sin deltagelse i projektet.
- **Gold Swedish**: Den amerikanska ståndpunkten fick bakslag från Tyskland, som har bekräftat sitt engagemang för projektet.
- **Unedited model** [42]: Amerikans position mødes af kritik fra Tyskland, som har bekræftet sin deltagelse i projektet.
- **Edit A (activation-informed), 8 dev passes** [45]: Amerikans position var överens med kritik från Tyskland, som har bekræftet sin deltagelse i projektet.
- **Edit A, interference-only objective** [3]: Antal vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad
- **Post-edit: regex swap of the 21 cognate forms** [46]: Amerikans position mødes af kritik från Tyskland, som har bekræftet sin deltagelse i projektet.
- **Activation steering (dev-tuned)** [48]: Amerikans position var överens med kritik från Tyskland, som har bekräftet sin deltagelse i projektet.
- **Decoding: repetition penalty 1.3** [24]: Americanposition var under critiken framtiden fromtill Tyrkenlands partnärhåndtering på projekten.
- **LoRA fine-tune (158 train pairs)** [52]: Amerikaner har försökt kritiska kritiken från Tyskland, som har bekräftat sin deltagelse i projektet.

### ntrex-1007-da
- **Source (da)**: Under et byrådsmøde i Holyoke, Massachusetts, bekræftede Warren, at hun overvejer at stille op.
- **Gold Swedish**: Under ett rådhusmöte i Holyoke, Massachusetts, bekräftade Warren att hon skulle överväga att ställa upp som kandidat.
- **Unedited model** [46]: Under en byrådsmøde i Holyoke, Massachusetts, bekræftede Warren, at han overvejer att stille op.
- **Edit A (activation-informed), 8 dev passes** [49]: Under ett byrådsmøde i Holyoke, Massachusetts, bekræftede Warren, att han overvejer att stille op.
- **Edit A, interference-only objective** [3]: vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag vad jag
- **Post-edit: regex swap of the 21 cognate forms** [47]: Under en byrådsmøde i Holyoke, Massachusetts, bekræftede Warren, att han overvejer att stille op.
- **Activation steering (dev-tuned)** [63]: Under en byrådsmöde i Holyoke, Massachusetts, bekräftade Warren, att han övervägde att ställa upp.
- **Decoding: repetition penalty 1.3** [32]: I det under en bryggebyrdsomme i Houghton, Massachussetts, blev Warren deres uppskattning att høre på.
- **LoRA fine-tune (158 train pairs)** [61]: Under en byrådsmöde i Holyoke, Massachusetts, bekräftade Warren att han övervakade att ställa in.

### ntrex-1010-da
- **Source (da)**: Warren gav sin mening om præsident Donald Trump til kende under byrådet og sagde, at han "fører landet i den forkerte retning."
- **Gold Swedish**: Warren vägde in på president Donald Trump under rådhusmötet och sa att han "tog detta land i fel riktning.
- **Unedited model** [37]: Warren skrev om Donald Trump i ett känsla, och han sade att han "fører landet i den forkerte retning."
- **Edit A (activation-informed), 8 dev passes** [33]: Warren skrev om Donald Trump från ett känsla från ett land som varit under ett äldre och äldre retning.
- **Edit A, interference-only objective** [3]: Värnu vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad vad
- **Post-edit: regex swap of the 21 cognate forms** [37]: Warren skrev om Donald Trump i ett känsla, och han sade att han "fører landet i den forkerte retning."
- **Activation steering (dev-tuned)** [44]: Wärnen gav sin mening om præsident Donald Trump till kende under byrådet och sagde, att han "fører landet i den forkerte retning."
- **Decoding: repetition penalty 1.3** [30]: Werner skrev ordret på en prisstidspersonenDonald Trump och sägade atthanan er färredomlandets vän.
- **LoRA fine-tune (158 train pairs)** [46]: Warren gav sin mening om præsident Donald Trump till kende under byrådet och sagde, att han "förde landet i den forkerte retning."

