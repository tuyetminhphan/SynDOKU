rule [
   ruleID "AL"

   left [
      edge [ source 1 target 2 label "=" ]   # aldehyde C=O
      edge [ source 4 target 5 label "-" ]   # donor alpha C-H
   ]

   context [
      node [ id 1 label "C" ]   # aldehyde carbon
      node [ id 2 label "O" ]   # aldehyde oxygen
      node [ id 3 label "H" ]   # aldehyde H

      node [ id 4 label "C" ]   # donor alpha carbon
      node [ id 5 label "H" ]   # transferred H
      node [ id 6 label "O" ]   # donor hydroxyl O
      node [ id 7 label "H" ]   # donor hydroxyl H

      node [ id 8 label "C" ]   # donor carbonyl carbon
      node [ id 9 label "O" ]   # donor carbonyl oxygen

      edge [ source 1 target 3 label "-" ]
      edge [ source 4 target 6 label "-" ]
      edge [ source 6 target 7 label "-" ]
      edge [ source 4 target 8 label "-" ]
      edge [ source 8 target 9 label "=" ]
   ]

   right [
      edge [ source 1 target 2 label "-" ]   # aldehyde O becomes alcohol O
      edge [ source 2 target 5 label "-" ]   # transferred H to alcohol
      edge [ source 1 target 4 label "-" ]   # new C-C aldol bond
   ]
]
