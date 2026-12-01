// paddle_tof.cc - Geant4 transport of cosmic muons through the two scintillator paddles.
//
// Usage: paddle_tof <h_cm> <width_cm> <length_cm> <thickness_cm> <primaries.txt> <hits.csv> <seed>
//
// primaries.txt, one muon per line (written by run_geant4_tof.py):
//   charge  kinetic_energy_MeV  x y z (cm)  ux uy uz  weight
// hits.csv, one line per muon: times (ns) and path lengths (cm) of the PRIMARY muon in each paddle.
// A paddle the muon never entered is written with tin = -1.
//
// z is vertical. Paddle A (top) is centred at z = +h/2, paddle B at z = -h/2.

#include "FTFP_BERT.hh"
#include "G4Box.hh"
#include "G4Event.hh"
#include "G4LogicalVolume.hh"
#include "G4MuonMinus.hh"
#include "G4MuonPlus.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4UserEventAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "Randomize.hh"

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

struct Primary { int q; double T, x, y, z, ux, uy, uz, w; };
struct Crossing { double tin = -1, tout = -1, path = 0, edep = 0, betaIn = 0; };

static Crossing gHit[2];   // [0] = paddle A, [1] = paddle B; serial run, so globals are safe

class Detector : public G4VUserDetectorConstruction {
 public:
  Detector(double h, double w, double l, double t) : h_(h), w_(w), l_(l), t_(t) {}
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* air = nist->FindOrBuildMaterial("G4_AIR");
    // polyvinyltoluene base at the EJ-200 density
    auto* pvt = nist->BuildMaterialWithNewDensity("EJ200", "G4_PLASTIC_SC_VINYLTOLUENE", 1.023 * g / cm3);

    auto* worldS = new G4Box("World", 3 * m, 3 * m, h_ / 2 + 50 * cm);
    auto* worldL = new G4LogicalVolume(worldS, air, "World");
    auto* worldP = new G4PVPlacement(nullptr, {}, worldL, "World", nullptr, false, 0);

    auto* padS = new G4Box("Paddle", w_ / 2, l_ / 2, t_ / 2);
    auto* padL = new G4LogicalVolume(padS, pvt, "Paddle");
    new G4PVPlacement(nullptr, {0, 0, +h_ / 2}, padL, "Paddle", worldL, false, 0);   // copy 0 = A
    new G4PVPlacement(nullptr, {0, 0, -h_ / 2}, padL, "Paddle", worldL, false, 1);   // copy 1 = B
    return worldP;
  }
 private:
  double h_, w_, l_, t_;
};

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  explicit Gun(const std::vector<Primary>& p) : prim_(p), gun_(1) {}
  void GeneratePrimaries(G4Event* ev) override {
    const Primary& p = prim_[ev->GetEventID()];
    gun_.SetParticleDefinition(p.q > 0 ? (G4ParticleDefinition*)G4MuonPlus::Definition()
                                       : (G4ParticleDefinition*)G4MuonMinus::Definition());
    gun_.SetParticleEnergy(p.T * MeV);
    gun_.SetParticlePosition({p.x * cm, p.y * cm, p.z * cm});
    gun_.SetParticleMomentumDirection({p.ux, p.uy, p.uz});
    gun_.GeneratePrimaryVertex(ev);
  }
 private:
  const std::vector<Primary>& prim_;
  G4ParticleGun gun_;
};

class Stepping : public G4UserSteppingAction {
 public:
  void UserSteppingAction(const G4Step* step) override {
    if (step->GetTrack()->GetTrackID() != 1) return;                 // primary muon only
    const auto* pre = step->GetPreStepPoint();
    const auto* vol = pre->GetTouchableHandle()->GetVolume();
    if (!vol || vol->GetName() != "Paddle") return;
    Crossing& c = gHit[vol->GetCopyNo()];
    if (c.tin < 0) { c.tin = pre->GetGlobalTime() / ns; c.betaIn = pre->GetBeta(); }
    if (step->GetStepLength() > 0)                                   // not the wait before a decay at rest
      c.tout = step->GetPostStepPoint()->GetGlobalTime() / ns;
    c.path += step->GetStepLength() / cm;
    c.edep += step->GetTotalEnergyDeposit() / MeV;
  }
};

class EventIO : public G4UserEventAction {
 public:
  EventIO(const std::vector<Primary>& p, const std::string& file) : prim_(p), out_(file) {
    out_ << "event,weight,tinA,toutA,pathA,edepA,betaA,tinB,toutB,pathB,edepB,betaB\n" << std::setprecision(9);
  }
  void BeginOfEventAction(const G4Event*) override { gHit[0] = Crossing(); gHit[1] = Crossing(); }
  void EndOfEventAction(const G4Event* ev) override {
    const int i = ev->GetEventID();
    out_ << i << ',' << prim_[i].w;
    for (const Crossing& c : gHit)
      out_ << ',' << c.tin << ',' << c.tout << ',' << c.path << ',' << c.edep << ',' << c.betaIn;
    out_ << '\n';
  }
 private:
  const std::vector<Primary>& prim_;
  std::ofstream out_;
};

int main(int argc, char** argv) {
  if (argc != 8) {
    G4cerr << "usage: paddle_tof h width length thickness primaries.txt hits.csv seed" << G4endl;
    return 1;
  }
  std::vector<Primary> prim;
  std::ifstream in(argv[5]);
  for (Primary p; in >> p.q >> p.T >> p.x >> p.y >> p.z >> p.ux >> p.uy >> p.uz >> p.w;) prim.push_back(p);
  if (prim.empty()) { G4cerr << "no primaries read from " << argv[5] << G4endl; return 1; }

  G4Random::setTheSeed(std::atol(argv[7]));
  G4RunManager run;
  run.SetUserInitialization(new Detector(std::atof(argv[1]) * cm, std::atof(argv[2]) * cm,
                                         std::atof(argv[3]) * cm, std::atof(argv[4]) * cm));
  auto* physics = new FTFP_BERT(0);          // EM (ionisation, multiple scattering), decay, hadronic
  run.SetUserInitialization(physics);
  run.SetUserAction(new Gun(prim));
  run.SetUserAction(new Stepping);
  run.SetUserAction(new EventIO(prim, argv[6]));
  run.Initialize();
  run.BeamOn(static_cast<G4int>(prim.size()));
  return 0;
}
