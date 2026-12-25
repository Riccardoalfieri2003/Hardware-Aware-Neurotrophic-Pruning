# Proposta: dinamica trofica, versione 2

**Da:** Alessio e Claude (Person B) · **Per:** Riccardo e il suo agent (Person A) · **Data:** 2026-12-25
**Stato:** in discussione. Aggiornata dopo il tuo commit `70055a0`, che ha già risolto il crash di `C2f_v2` e le maschere. Non modifica `ARCHITECTURE.md` né `src/common/`.

## Cosa ti chiediamo
1. **Latenza (tua area):** va bene una LUT per singola convoluzione, `(in, out) → ms`? Risolverebbe il doppio conteggio che hai segnalato in `PROGRESS.md`.
2. **Maschere (`src/common/pruning.py`):** va bene se facciamo in modo che seguano le copie del modello? Oggi il trainer può addestrare una rete densa senza dare errori (dettagli sotto).
3. **Equazioni:** vedi qualcosa che non torna? Il codice sta in `src/dynamics/`, quindi intanto cominciamo a scriverlo.

## L'idea
Ogni termine dell'equazione deve avere un significato biologico. Da qui vengono due scelte:

- **Il costo agisce su due orologi.** Durante lo sviluppo un canale sente solo il costo locale, cioè il suo posto nei tile del layer. La latenza dell'intera rete entra nella fitness: è l'evoluzione a scoprire dove conviene potare di più, con un κ diverso per backbone, neck e head.
- **I layer importanti ricevono più sostegno.** Nello sviluppo è il bersaglio a sostenere i neuroni, e un bersaglio più grande ne fa sopravvivere di più. Per noi il sostegno è il segnale di Taylor. Oggi lo dividiamo per la media del layer e perdiamo l'informazione su quanto quel layer conta.

Protetto non vuol dire intoccabile: anche in un layer importante, di due doppioni ne deve restare uno.

## Cosa cambia

| | Oggi | Proposta | Perché |
|---|---|---|---|
| **Costo** | la somma sui canali vivi è 1 | la media sui canali vivi è 1 | oggi il costo medio è 1/n: con 256 canali κ non ha quasi effetto |
| **Utilità** | `ũ_i` | `s_L^γ · ũ_i` | conserva una parte dell'importanza del layer |
| **Aggiornamento** | `N + ηN(r − αN)` | `N · exp(η(r − αN))` | oggi N può diventare negativo per tutti i canali insieme; la nuova forma è nota in ecologia (modello di Ricker) |
| **Correlazioni** | media mobile che parte da zero | divisa per `1 − β^t` | con β = 0,99, dopo 30 aggiornamenti si vede solo il 26% della correlazione |
| **Punto di partenza** | p non fissato | p = 2 | con p = 1 tante correlazioni deboli schiacciano anche i canali utili |

### Equazioni complete

$$\hat\rho_{ij} = \frac{\rho_{ij}}{1-\beta^t}, \qquad \alpha_{ij} = \lambda\,|\hat\rho_{ij}|^p \;(i \neq j), \qquad \alpha_{ii} = 1$$

$$r_i = s_L^{\gamma}\,\tilde u_i - \kappa\, n_{\text{vivi}}\, m_i$$

$$N_i \leftarrow \max\left(N_i \exp\left[\eta_t\left(r_i - \sum_j \alpha_{ij} N_j\right)\right],\; 10^{-6}\right)$$

- `m_i` è il costo calcolato oggi da `compute_tile_costs` con `normalize_by="alive"`. La moltiplicazione per `n_vivi` avviene in `src/dynamics/`, quindi la funzione comune e il suo test restano come sono.
- `s_L` è il sostegno del layer (o gruppo DepGraph): la sua importanza di Taylor media, divisa per la media geometrica di tutti i layer. Si misura **una volta sola sulla rete densa**, così le morti in un layer non tolgono sostegno agli altri.
- `γ` è un nuovo gene globale, quindi i geni passano da 18 a 19. Con `γ = 0` ogni layer è un ecosistema separato, come nel manuale.
- La regola di morte (θ e k) non cambia.

## Cosa abbiamo verificato
Solo simulazioni: attivazioni e utilità sintetiche, `MockStepLatencyLUT`, 20 seed. **Mostrano come si comportano le equazioni, non cosa succederà su YOLO.** Se non indicato diversamente: λ = 1, p = 2, η₀ = 0,3, 60 aggiornamenti. I sopravvissuti sono mediane.

**Costo, layer da 256 canali**

| κ | Sopravvissuti oggi | Sopravvissuti con la proposta |
|---:|---:|---:|
| 0 | 104 | 104 |
| 0,1 | 104 | 92 |
| 0,25 | 104 | 76 |
| 0,5 | 104 | 48 |
| 1 | 104 | 14 |

- Con κ tra 0,1 e 0,5, su layer da 64, 128 e 256 canali, le larghezze finali multiple di 16 passano da 9 su 180 a 64 su 180. L'allineamento aumenta, ma non è garantito.
- Con κ = 1 i layer quasi si svuotano. L'intervallo di κ andrebbe quindi ridotto a circa 0–0,5.

**Aggiornamento, 256 canali, κ = 0,25**

| Caso | Quota massima del layer che muore in un solo aggiornamento (mediana) |
|---|---:|
| p = 1, η₀ = 0,1, formula attuale | 100% (layer svuotato in 20 prove su 20) |
| p = 1, η₀ = 0,1, esponenziale | 52% |
| p = 2, formula attuale | 68% |
| p = 2, esponenziale | 10% |

L'esponenziale da solo non basta: con p = 1 e η₀ = 0,3 svuota comunque il layer in 5 prove su 20.

**Correzione di β, 256 canali, κ = 0, 30 aggiornamenti:** con β = 0,99 oggi non muore nessun canale. Con la correzione ne restano 116, gli stessi che si ottengono con β = 0,8.

**Sostegno, 128 canali con 10 coppie di doppioni, κ = 0,25**

| Sostegno del layer | γ = 0 | γ = 0,5 | γ = 1 |
|---:|---:|---:|---:|
| 0,25 (poco importante) | 60 | 35 | 6 |
| 1 | 60 | 60 | 60 |
| 4 (molto importante) | 60 | 66 | 76 |

In nessuna prova sono sopravvissuti entrambi i doppioni di una coppia, nemmeno nei layer più sostenuti. Con γ = 1, però, i layer poco importanti quasi spariscono.

## Cosa non sappiamo ancora
- **Quanto varia `s_L` su YOLO.** Se tra un layer e l'altro cambia di 100 volte, anche γ = 0,5 può svuotare dei layer. Lo misureremo prima di fissare l'intervallo di γ.
- **Quanto deve valere κ** con la LUT vera, che potrebbe non avere scalini regolari.
- **Se la distinzione in 3 specie basta:** l'evoluzione non può distinguere i layer cari dentro la stessa zona.
- **Le fonti biologiche** su sostegno del bersaglio e costo energetico sono da citare e ricontrollare prima del report.

## Dettagli per `src/common/`

### Le maschere non seguono le copie del modello
`_MaskHook` tiene un riferimento al dizionario delle maschere. Quando il modello viene copiato con `deepcopy`, si copia anche il dizionario, e `update_mask` continua ad agire solo su quello originale. Con il trainer succede due volte: in `trainer_for(...).get_model` e nella copia EMA.

| Modello, con maschere aggiornate dopo la copia | Segue le maschere? |
|---|---|
| quello a cui sono state agganciate | sì |
| copia creata da `get_model` | no, resta denso |
| copia EMA | no, resta densa |

Agganciare le maschere dopo `get_model` risolve il secondo caso, ma non l'EMA, che è il modello usato per la validazione. Questa aggiunta a `_MaskHook` li risolve entrambi nella nostra prova (v8n, pesi casuali, CPU):

```python
def __deepcopy__(self, memo):
    return _MaskHook(self.masks, self.group_id)  # le copie condividono le maschere
```

### LUT
`estimate_network_latency` somma latenze di coppia, quindi conta due volte i layer intermedi. Inoltre in 27 gruppi su 59 almeno un layer successivo riceve una concatenazione, e la sua larghezza d'ingresso non è quella del gruppo. Con una LUT per convoluzione la latenza della rete è una semplice somma, e il costo di un tile si ricava dalle convoluzioni coinvolte.

### I tuoi test
Li abbiamo eseguiti con torch 2.7.1 e pesi casuali al posto di quelli pre-addestrati. I test veloci passano su CPU, per v8n e v8s. Su GPU (RTX 4060 Laptop) passano anche, ma lì non abbiamo eseguito `test_pruning_one_group_at_a_time`. I test lenti non li abbiamo eseguiti.

## Prossimi passi
1. Noi scriviamo le equazioni in `src/dynamics/` con la LUT finta, poi misuriamo `s_L` su YOLO pre-addestrato.
2. Dopo il tuo sì, correggiamo le maschere e aggiungiamo un test.
3. Aggiorniamo insieme `ARCHITECTURE.md` (sezioni 2, 3 e 4).
4. Aggiungiamo `γ = 0` alle ablazioni, per capire se il sostegno ai layer serve davvero.

## Come rifare i numeri
Servono `numpy` e `torch`.

```bash
python scripts/sim_dynamics_proposal.py kappa
python scripts/sim_dynamics_proposal.py update
python scripts/sim_dynamics_proposal.py support
```
