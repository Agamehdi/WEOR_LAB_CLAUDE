# 1. Two ways to work
**My project** is a model that you build yourself: geometry, faults, layers, contacts, pressure, fluids, wells, dates. The simulator runs the history, observation points are laid over the result, and any recovery method is forecast from the end of the history.

**Ready-made studies** are three finished fields with a hidden reference model, a formal history match and 30 calculated strategies. Their approach is described in the next section.

Both use the same simulator. All fields are synthetic.
---
# 2. How a project is calculated
**Structure.** The top surface is an analytic shape (anticline, dome, double culmination, nose, monocline, reef, horst) or your own depth points, interpolated by radial functions. Undulation and local bumps are added. Faults cut the corner-point grid and displace the layers; flow across a fault uses the sand-to-sand contact and the transmissibility factor.

**Properties.** Porosity of each layer is a Gaussian random field with the chosen mean, spread and correlation lengths. Permeability follows porosity through a log-linear law with extra scatter. Channels are optional.

**Initial state.** Pressure is given at a datum and follows the fluid gradients. Water saturation above the contact follows the capillary-gravity transition (J-function). OWC and GOC may lie anywhere in the trap.

**Wells.** The chosen design is laid over the oil area and the requested number of producers and injectors is taken from it. Every well may be moved, and has a start date, an optional shut-in date and an optional date of conversion to injection. These dates also act in the prediction.

**History run.** Producers follow liquid rate or bottom-hole pressure. Injectors follow their own rates or a voidage replacement ratio. The mean of each well's rate is your input; a small monthly variation makes the schedule irregular.

**Observation points.** There are two kinds:
- *Generated points* are the simulated curve plus a smooth deviation ("mismatch"), random scatter and an optional offset, set separately for every variable. They illustrate a match. They are not measurements, and the quality of such a match is chosen by you, not achieved by calibration. Say this in the thesis.
- *Imported points* come from your CSV file and may be real measurements.

**Ensemble and history match.** The ensemble varies permeability, porosity, fault transmissibility, relative permeability and the aquifer around the project model. ES-MDA then fits the ensemble to the observation points of the wells (section 6). When the points were generated from the project model itself, the match shows that the method works; it proves nothing about a real field.

**Prediction.** Every scenario starts from the saved state at the end of the history. Each method has default parameters (slug size, concentration, cycle, solvent, pattern) that can be changed. Prediction always begins on the day the history ends.
---
# 3. Approach of the ready-made studies
Real field data are confidential, so the study is a **twin experiment**, the principle behind benchmarks such as PUNQ-S3 and Brugge:

1. A **reference field** is generated: anticline, faults, sinuous channels and its own rock and fluid parameters.
2. It is produced for 14 years and "measured" with random error, a separator drift shared by all wells, gauge bias, missing points and shut-ins.
3. The **engineer's model** never sees the reference. It knows the structure, the well logs and the measurements. Channels are absent from its geostatistics, so a perfect match is impossible.
4. Strategies are planned on the engineer's model and then **tested on the hidden reference**.

Always call the points **"synthetic observation data"** in the thesis. They must not be presented as real measurements.
---
# 4. Mathematical model
Mass balance for water, oil, gas and solvent (CO₂, N₂, CH₄):

$$\frac{\partial}{\partial t}\left(\phi\sum_\alpha b_\alpha S_\alpha x_{c\alpha}\right)+\nabla\cdot\sum_\alpha b_\alpha x_{c\alpha}\mathbf{u}_\alpha=q_c,\qquad \mathbf{u}_\alpha=-\frac{k\,k_{r\alpha}}{\mu_\alpha}\left(\nabla p_\alpha-\rho_\alpha g\nabla z\right)$$

The numerical method is a **volume-balance IMPEC** formulation (Ács, Doleschall & Farkas, 1985). Pressure and bottom-hole pressures are solved implicitly, component transport explicitly:

$$\left(\frac{dV_p}{dp}-\frac{\partial V_f}{\partial p}\right)\frac{p^{n+1}-p^{n}}{\Delta t}=\frac{V_f-V_p}{\Delta t}+\sum_c \bar V_c\left(\text{flux}_c+q_c\right)$$

- Time steps follow the local CFL number. A step is rejected and shortened when the volume error exceeds 3% or a mass turns negative.
- The linear system is solved by BiCGSTAB with an ILU(0) preconditioner.
- The grid is corner-point. Non-neighbour connections are computed between layers displaced across a fault.
- Wells: Peaceman model, liquid-rate or bottom-hole pressure control with automatic switching.
- Aquifer: Fetkovich model.
- Geomechanics and dual porosity are not included.
---
# 5. EOR mechanisms and simplifications
| Method | Model | Simplification |
|---|---|---|
| Polymer | Flory–Huggins viscosity, salinity effect, irreversible Langmuir adsorption, residual resistance, inaccessible pore volume | No shear or degradation |
| Surfactant, SP, ASP | IFT → capillary number → lower residual oil; alkali lowers adsorption | No microemulsion phase behaviour or optimal salinity |
| Low salinity | Interpolation of residual oil and krw with salinity (Jerauld type) | No ion exchange |
| CO₂, N₂, CH₄ | Four-component solvent model, Todd–Longstaff mixing, MMP | No CO₂ dissolution in water or immiscible oil |
| WAG, SWAG | Alternating or simultaneous injection, Land/Carlson trapping | Hysteresis in gas only |
| Foam WAG | Gas mobility reduction by surfactant concentration and water saturation | Local equilibrium |
| Hot water | Energy balance, Andrade viscosity, cap/base-rock loss (Vinsome–Westerveld) | No steam |
| Gel | Resistance factor in thief layers near injectors | No gelation kinetics |

**SWAG** is the method sometimes called water-gas mixture ("WGM"). Chemical parameters are typical values; a real project needs core tests.
---
# 6. History matching: ES-MDA
The parameter vector $m$ of each model holds $\ln k$ and porosity of every cell, fault transmissibilities, $k_v/k_h$, relative-permeability end points and exponents, and the aquifer size.

$$m_j^{i+1}=m_j^{i}+\rho\circ C_{MD}\left(C_{DD}+\alpha_i C_D\right)^{-1}\left(d_{obs}+\sqrt{\alpha_i}\,C_D^{1/2}z_d-g(m_j^i)\right),\qquad \sum_i \frac{1}{\alpha_i}=1$$

- Data: quarterly averages of water cut, gas-oil ratio and bottom-hole pressure.
- $\rho$: Gaspari–Cohn localisation, which removes spurious correlations with distant wells.
- The last 24 months are not used and are kept as a **blind test**.
- The measurement-error variance is inflated to account for model error.
- The "main model" is the one with the lowest mismatch in the calibration period. All shipped forecasts use it.
- **Match quality** (good, medium, weak, custom): among all models simulated from the prior ensemble to the last iteration, the one whose error is closest to the chosen level is shown. Curves are never altered, and the errors on the page are those of that model.
- Under **Re-run** you can change the frequency of the data and the assumed measurement error. Fewer data and a larger error give a looser match.
- The liquid rate is imposed on the model as a control. The field gas rate is computed from the oil-weighted mean of the measured GOR. Reservoir-pressure points (quarterly, ±3 bar) are not used in the calibration, only as a check.
---
# 7. Forecast and control
- Monthly injection is set from the previous month's reservoir voidage: $Q_{inj}=VRR\cdot(q_oB_o+q_wB_w+q_g^{free}B_g)$.
- Patterns (line drive, 5-, 7- and 9-spot) are laid out automatically on the oil area. Nearby old wells are reused and the rest are drilled.
- Infill wells are placed where remaining mobile oil and permeability are highest.
- A well is shut after three consecutive months above the water-cut limit and choked above the GOR limit.
- **Note:** pattern cases use more wells. When you compare them with EOR cases on the existing wells, look at NPV and the well count too.
---
# 8. Optimisation and machine learning
1. Initial simulations follow a **Latin hypercube** design.
2. A **Gaussian process** (Matérn 5/2) serves as the surrogate. Its accuracy is checked by leave-one-out Q².
3. **Expected improvement (EI)** selects the next simulations.
4. **Sobol indices** show which variable affects the result most.
5. **EnOpt** optimises the controls for the mean NPV over several geological models (robust optimisation).
---
# 9. Analysis methods
- **Flow diagnostics:** time of flight and injector-producer allocation in the average flow field (Møyner, Krogstad & Lie, 2015). F–Φ curve and dynamic Lorenz coefficient.
- **CRM:** capacitance–resistance model (Yousef et al., 2006; Sayarpour et al., 2009). Coefficients are found by non-negative least squares.
- **Chan plot, Hall plot, Arps decline, Welge method, Dykstra–Parsons coefficient.**
- **Sweep:** $E = E_v\cdot E_d$.
- **NPV:** $\sum_t CF_t/(1+r)^t$. Prices are the user's assumptions.
---
# 10. Limitations
- The field is synthetic: numbers do not describe any real field. The value lies in comparing methods and in the workflow.
- No compositional equation of state; miscible CO₂ is approximated by Todd–Longstaff.
- Polymer, solvent and thermal modules are checked against analytical solutions. Surfactant and foam are checked by mass balance only, not against an independent simulator.
- Cells are 80–100 m wide. Small-scale viscous fingering is approximated, and chemical fronts are numerically smeared.
- Economic results depend strongly on the assumptions.
---
# 11. References
Check volume and page numbers against the originals before citing.
- Ács G., Doleschall S., Farkas É. General Purpose Compositional Model. *SPE Journal*, 1985.
- Arps J.J. Analysis of Decline Curves. *Transactions of the AIME*, 1945.
- Buckley S.E., Leverett M.C. Mechanism of Fluid Displacement in Sands. *Transactions of the AIME*, 1942.
- Chan K.S. Water Control Diagnostic Plots. SPE 30775, 1995.
- Chen Y., Oliver D.S., Zhang D. Efficient Ensemble-Based Closed-Loop Production Optimization. *SPE Journal*, 2009.
- Emerick A.A., Reynolds A.C. Ensemble smoother with multiple data assimilation. *Computers & Geosciences*, 2013.
- Fetkovich M.J. A Simplified Approach to Water Influx Calculations. *Journal of Petroleum Technology*, 1971.
- Floris F.J.T. et al. Methods for quantifying the uncertainty of production forecasts (PUNQ). *Petroleum Geoscience*, 2001.
- Hall H.N. How to Analyze Waterflood Injection Well Performance. *World Oil*, 1963.
- Jerauld G.R. et al. Modeling Low-Salinity Waterflooding. *SPE Reservoir Evaluation & Engineering*, 2008.
- Land C.S. Calculation of Imbibition Relative Permeability from Rock Properties. *SPE Journal*, 1968.
- Møyner O., Krogstad S., Lie K.-A. The Application of Flow Diagnostics for Reservoir Management. *SPE Journal*, 20, 306–323, 2015.
- Peaceman D.W. Interpretation of Well-Block Pressures in Numerical Reservoir Simulation. *SPE Journal*, 1978.
- Peters L. et al. Results of the Brugge Benchmark Study. *SPE Reservoir Evaluation & Engineering*, 2010.
- Sayarpour M. et al. The use of capacitance–resistance models for rapid estimation of waterflood performance. *Journal of Petroleum Science and Engineering*, 2009.
- Taber J.J., Martin F.D., Seright R.S. EOR Screening Criteria Revisited, Part 1. *SPE Reservoir Engineering*, 1997.
- Todd M.R., Longstaff W.J. The Development, Testing and Application of a Numerical Simulator for Predicting Miscible Flood Performance. *Journal of Petroleum Technology*, 1972.
- Vinsome P.K.W., Westerveld J. A Simple Method for Predicting Cap and Base Rock Heat Losses in Thermal Reservoir Simulators. *Journal of Canadian Petroleum Technology*, 1980.
- Welge H.J. A Simplified Method for Computing Oil Recovery by Gas or Water Drive. *Transactions of the AIME*, 1952.
- Yousef A.A. et al. A Capacitance Model to Infer Interwell Connectivity. *SPE Reservoir Evaluation & Engineering*, 2006.
