function bytes = fileDigest(filename)
%FILEDIGEST Return a streamed SHA-256 hash of a file.
algorithm = System.Security.Cryptography.SHA256.Create();
stream = System.IO.File.OpenRead(filename);
cleanup = onCleanup(@() stream.Dispose());
bytes = uint8(algorithm.ComputeHash(stream));
algorithm.Dispose();
end
